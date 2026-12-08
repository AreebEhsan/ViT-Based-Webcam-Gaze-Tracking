import argparse
import csv
import json
import os
import subprocess
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from calibrate import (GazePipeline, apply_calibration, get_screen_size, open_fullscreen_window,
                       run_calibration, save_timing)
from train import BACKBONES

"""
Gaze communication board (Tier 1).
A full-screen board of large tiles controlled only by gaze. Looking at a tile long enough (dwell)
selects it. The user can type with a two-step keyboard, pick ready-made phrases from groups,
re-use past messages from history, and the laptop speaks the message aloud for them.
Phrase groups live in phrases.json so they can be edited and extended.

"""

TOP_BAR_FRACTION = 0.18      # top part of the screen shows the message and status and is not selectable
DWELL_SECONDS = 1.2          # look at a tile this long to select it
COOLDOWN_SECONDS = 0.6       # pause after a selection so the next tile doesn't fire right away
SMOOTHING_FRAMES = 8         # frames averaged for the gaze cursor
HISTORY_SIZE = 50            # how many past messages to keep

LETTER_GROUPS = ["A B C D E", "F G H I J", "K L M N O", "P Q R S T", "U V W X Y", "Z . ? ! ,"]

DEFAULT_PHRASES = {
    "Questions": ["I have a question", "What?", "When?", "How?", "Where?", "Who?"],
    "Daily essentials": ["I am hungry", "I need water", "I need my medicine", "I need a shower",
                         "I feel unwell", "I need the bathroom"],
    "Responses": ["Yes", "No", "Maybe", "Thank you", "Please wait", "I don't know"],
    "My phrases": [],
}

# Colors (BGR)
BACKGROUND = (30, 30, 30)
TILE = (70, 70, 70)
TILE_HOVER = (110, 90, 40)
TILE_EMPTY = (45, 45, 45)
RING = (80, 220, 120)
TEXT = (255, 255, 255)
TEXT_DIM = (170, 170, 170)
ALERT = (40, 40, 220)


# 1. Speaking and saving

"""Speaking text aloud with the Windows built-in voice, without freezing the app"""
def speak(text):
    clean_text = "".join(ch for ch in text if ch.isalnum() or ch in " .,?!")  # keep the command safe
    if os.name != "nt":
        print(f"[speak] {clean_text}")  # not on Windows: just print it
        return
    command = ("Add-Type -AssemblyName System.Speech; "
               "(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('" + clean_text + "')")
    subprocess.Popen(["powershell", "-NoProfile", "-Command", command],  # -NoProfile: starts fast
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def load_json(path, default):
    if Path(path).exists():
        with open(path) as f:
            return json.load(f)
    return default


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# 2. Tile layout

"""Rectangles (x0, y0, x1, y1) of the 9 tiles below the top bar"""
def tile_rectangles(screen_width, screen_height):
    top = int(screen_height * TOP_BAR_FRACTION)
    tile_width = screen_width // 3
    tile_height = (screen_height - top) // 3
    rectangles = []
    for row in range(3):
        for column in range(3):
            x0, y0 = column * tile_width, top + row * tile_height
            rectangles.append((x0 + 8, y0 + 8, x0 + tile_width - 8, y0 + tile_height - 8))  # 8 px gap
    return rectangles


"""Index (0-8) of the tile under a screen point, or None in the top bar"""
def tile_index_at(point, screen_width, screen_height):
    top = screen_height * TOP_BAR_FRACTION
    if point[1] < top:
        return None
    column = int(np.clip(point[0] / screen_width * 3, 0, 2))
    row = int(np.clip((point[1] - top) / (screen_height - top) * 3, 0, 2))
    return row * 3 + column


"""Fitting a list of (label, action) items onto 9 tiles, with More and Back tiles when needed"""
def page_of_tiles(items, page, back_action):
    if len(items) <= 8:
        tiles = items + [("", None)] * (8 - len(items))
        return tiles + [("Back", back_action)]
    per_page = 7
    start = page * per_page
    tiles = items[start:start + per_page]
    tiles = tiles + [("", None)] * (per_page - len(tiles))
    has_more = start + per_page < len(items)
    tiles.append(("More", ("next_page",)) if has_more else ("Start", ("first_page",)))
    tiles.append(("Back", back_action))
    return tiles


# 3. Drawing

def draw_text_centered(canvas, text, center_x, center_y, max_width, color=TEXT, scale=2.0):
    words = text.split(" ")
    lines = [text]
    width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)[0][0]
    if width > max_width and len(words) > 1:  # long label: split into two lines
        half = (len(words) + 1) // 2
        lines = [" ".join(words[:half]), " ".join(words[half:])]
    for _ in range(10):  # shrink until every line fits
        widest = max(cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)[0][0] for line in lines)
        if widest <= max_width:
            break
        scale *= 0.85
    line_height = int(45 * scale)
    first_y = center_y - (len(lines) - 1) * line_height // 2
    for i, line in enumerate(lines):
        size = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)[0]
        cv2.putText(canvas, line, (center_x - size[0] // 2, first_y + i * line_height + size[1] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, 3)


def draw_tiles(canvas, tiles, rectangles, hover_index, dwell_progress):
    for index, ((label, action), (x0, y0, x1, y1)) in enumerate(zip(tiles, rectangles)):
        if action is None:
            cv2.rectangle(canvas, (x0, y0), (x1, y1), TILE_EMPTY, -1)
            continue
        color = TILE_HOVER if index == hover_index else TILE
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, -1)
        draw_text_centered(canvas, label, (x0 + x1) // 2, (y0 + y1) // 2, x1 - x0 - 40)
        if index == hover_index and dwell_progress > 0:  # progress ring fills while dwelling
            center = ((x0 + x1) // 2, y1 - 45)
            cv2.ellipse(canvas, center, (28, 28), -90, 0, int(360 * dwell_progress), RING, 8)


def draw_top_bar(canvas, screen_width, screen_height, message, status, task_text):
    top = int(screen_height * TOP_BAR_FRACTION)
    cv2.rectangle(canvas, (0, 0), (screen_width, top), (20, 20, 20), -1)
    shown = message[-40:] if message else "(type or pick a phrase)"  # last 40 characters fit on screen
    cv2.putText(canvas, shown + ("_" if message else ""), (30, int(top * 0.55)),
                cv2.FONT_HERSHEY_SIMPLEX, 2.2, TEXT if message else TEXT_DIM, 4)
    cv2.putText(canvas, status, (30, top - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_DIM, 2)
    if task_text:
        size = cv2.getTextSize(task_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
        cv2.putText(canvas, task_text, (screen_width - size[0] - 30, top - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)


# 4. The board: screens, actions and state

class CommunicationBoard:
    """Keeps the current screen, the typed message, phrases and history, and runs tile actions."""

    def __init__(self, phrases_path, history_path, log_path, typing_task):
        self.phrases_path = phrases_path
        self.history_path = history_path
        self.phrases = load_json(phrases_path, DEFAULT_PHRASES)
        save_json(phrases_path, self.phrases)  # write the defaults the first time so they can be edited
        self.history = load_json(history_path, [])
        self.screen = ("home",)
        self.page = 0
        self.message = ""
        self.paused = False
        self.alert_until = 0.0
        self.selection_count = 0
        self.recalibrate_requested = False

        self.log_file = open(log_path, "w", newline="")
        self.log_writer = csv.writer(self.log_file)
        self.log_writer.writerow(["time_s", "screen", "tile", "message_after"])
        self.start_time = time.perf_counter()

        # Typing task: type a fixed phrase, measure time and characters per minute
        self.typing_task = typing_task.upper() if typing_task else None
        self.task_start = None
        self.task_selections = 0
        self.task_deletes = 0
        self.task_results = []

    """The 9 (label, action) tiles of the current screen"""
    def current_tiles(self):
        name = self.screen[0]
        if self.paused:
            return [("", None)] * 4 + [("Resume", ("resume",))] + [("", None)] * 4
        if name == "home":
            return [("Keyboard", ("goto", "keyboard")), ("Phrases", ("goto", "phrase_groups")),
                    ("History", ("goto", "history")),
                    ("Speak message", ("speak_message",)), ("Clear message", ("clear",)),
                    ("Recalibrate", ("recalibrate",)),
                    ("Pause", ("pause",)), ("Call for help", ("call_help",)), ("", None)]
        if name == "keyboard":
            tiles = [(group, ("goto", "letters", group)) for group in LETTER_GROUPS]
            return tiles + [("Space", ("type", " ")), ("Delete", ("delete",)), ("More", ("goto", "keyboard_more"))]
        if name == "letters":
            letters = self.screen[1].split(" ")
            tiles = [(letter, ("type", letter)) for letter in letters]
            tiles += [("", None)] * (5 - len(tiles))
            return tiles + [("Space", ("type", " ")), ("Delete", ("delete",)),
                            ("Speak", ("speak_message",)), ("Back", ("goto", "keyboard"))]
        if name == "keyboard_more":
            return [("Speak", ("speak_message",)), ("Save to my phrases", ("save_phrase",)),
                    ("Clear", ("clear",)), ("", None), ("", None), ("", None),
                    ("Keyboard", ("goto", "keyboard")), ("", None), ("Home", ("goto", "home"))]
        if name == "phrase_groups":
            items = [(group, ("goto", "phrases", group)) for group in self.phrases]
            return page_of_tiles(items, self.page, ("goto", "home"))
        if name == "phrases":
            group = self.screen[1]
            items = [(phrase, ("say", phrase)) for phrase in self.phrases.get(group, [])]
            return page_of_tiles(items, self.page, ("goto", "phrase_groups"))
        if name == "history":
            items = [(text, ("say", text)) for text in self.history]
            return page_of_tiles(items, self.page, ("goto", "home"))
        return [("Home", ("goto", "home"))] + [("", None)] * 8

    def add_to_history(self, text):
        if text and (not self.history or self.history[0] != text):  # newest first, skip exact repeats
            self.history.insert(0, text)
            self.history = self.history[:HISTORY_SIZE]
            save_json(self.history_path, self.history)

    """Running the action of a selected tile"""
    def run_action(self, label, action):
        kind = action[0]
        self.selection_count += 1
        if self.typing_task and self.screen[0] in ("keyboard", "letters", "keyboard_more"):
            if self.task_start is None:
                self.task_start = time.perf_counter()  # task timer starts at the first keyboard selection
            self.task_selections += 1

        if kind == "goto":
            self.screen = action[1:]
            self.page = 0
        elif kind == "type":
            self.message += action[1]
            self.screen = ("keyboard",)  # back to the letter groups after each letter
        elif kind == "delete":
            self.message = self.message[:-1]
            self.task_deletes += 1
        elif kind == "clear":
            self.message = ""
        elif kind == "speak_message":
            if self.message.strip():
                speak(self.message)
                self.add_to_history(self.message.strip())
        elif kind == "say":
            speak(action[1])
            self.add_to_history(action[1])
        elif kind == "save_phrase":
            text = self.message.strip()
            if text and text not in self.phrases["My phrases"]:
                self.phrases.setdefault("My phrases", []).append(text)
                save_json(self.phrases_path, self.phrases)
        elif kind == "next_page":
            self.page += 1
        elif kind == "first_page":
            self.page = 0
        elif kind == "pause":
            self.paused = True
        elif kind == "resume":
            self.paused = False
        elif kind == "call_help":
            speak("I need help. Please come here.")
            self.alert_until = time.perf_counter() + 5.0  # flash the screen for 5 seconds
        elif kind == "recalibrate":
            self.recalibrate_requested = True

        self.log_writer.writerow([f"{time.perf_counter() - self.start_time:.2f}", "/".join(self.screen),
                                  label, self.message])
        self.check_typing_task()

    def check_typing_task(self):
        if self.typing_task and self.task_start is not None and self.message.strip() == self.typing_task:
            seconds = time.perf_counter() - self.task_start
            characters = len(self.typing_task)
            result = {"target": self.typing_task, "seconds": round(seconds, 1), "characters": characters,
                      "chars_per_minute": round(60 * characters / seconds, 1),
                      "selections": self.task_selections, "deletes": self.task_deletes}
            self.task_results.append(result)
            print(f"typing task done: {result}")
            self.message = ""  # ready for the next attempt
            self.task_start, self.task_selections, self.task_deletes = None, 0, 0

    def close(self):
        self.log_file.close()


# 5. Main loop: gaze -> tile -> dwell -> action

def run_board(pipeline, window, weights, board, screen_width, screen_height, dwell_seconds):
    rectangles = tile_rectangles(screen_width, screen_height)
    recent_points = deque(maxlen=SMOOTHING_FRAMES)
    hover_index, hover_start, cooldown_until = None, 0.0, 0.0
    blocked_index = None  # after a selection, the gaze must leave that tile before it can select again
    previous_time, fps = time.perf_counter(), 0.0

    while True:
        gaze_point = pipeline.next_gaze_point()
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - previous_time, 1e-6)
        previous_time = now

        if gaze_point is not None:
            recent_points.append(apply_calibration(weights, gaze_point))
        cursor = np.mean(recent_points, axis=0) if len(recent_points) > 0 else None  # smoothed gaze

        tiles = board.current_tiles()
        index = tile_index_at(cursor, screen_width, screen_height) if cursor is not None else None
        if index is not None and tiles[index][1] is None:
            index = None  # empty tiles do nothing
        if index != blocked_index:
            blocked_index = None  # gaze moved away, the tile is armed again
        if index is not None and index == blocked_index:
            index = None  # still looking at the tile just selected: no repeat

        # Dwell: the same tile for long enough selects it (twice as long to resume from pause)
        needed = dwell_seconds * (2 if board.paused else 1)
        if index != hover_index:
            hover_index, hover_start = index, now
        progress = 0.0
        if hover_index is not None and now > cooldown_until:
            progress = min((now - hover_start) / needed, 1.0)
            if progress >= 1.0:
                label, action = tiles[hover_index]
                board.run_action(label, action)
                cooldown_until = now + COOLDOWN_SECONDS
                blocked_index = hover_index
                hover_index = None
                progress = 0.0
        if board.recalibrate_requested:
            return "recalibrate"

        # Drawing
        canvas = np.full((screen_height, screen_width, 3), BACKGROUND, dtype=np.uint8)
        if now < board.alert_until and int(now * 4) % 2 == 0:
            canvas[:] = ALERT  # flashing help alert
        draw_tiles(canvas, board.current_tiles(), rectangles, hover_index, progress)
        recent_latency = np.median(pipeline.stage_times["total"][-30:]) * 1000 if pipeline.stage_times["total"] else 0
        status = (f"{'PAUSED  ' if board.paused else ''}{board.screen[0]}   {fps:.0f} fps   "
                  f"{recent_latency:.0f} ms   selections {board.selection_count}   Esc quits")
        task_text = f"Task: type '{board.typing_task}'" if board.typing_task else ""
        draw_top_bar(canvas, screen_width, screen_height, board.message, status, task_text)
        if cursor is not None:
            cursor_px = (int(np.clip(cursor[0], 0, screen_width - 1)), int(np.clip(cursor[1], 0, screen_height - 1)))
            cv2.circle(canvas, cursor_px, 22, (0, 200, 255), 3)

        cv2.imshow(window, canvas)
        if cv2.waitKey(1) & 0xFF == 27:  # Esc quits
            return "quit"


# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--landmarker", default="face_landmarker.task")
    parser.add_argument("--focal", type=float, default=None, help="webcam focal length in pixels")
    parser.add_argument("--backbone", choices=BACKBONES, default="deit")
    parser.add_argument("--checkpoint", default="runs/deit_test-p14/model.pt",
                        help="trained on 14 people (leave-one-out run that held out p14)")
    parser.add_argument("--screen-width", type=int, default=None)
    parser.add_argument("--screen-height", type=int, default=None)
    parser.add_argument("--dwell", type=float, default=DWELL_SECONDS, help="seconds of looking to select")
    parser.add_argument("--task", default=None, help='typing task, e.g. --task "I NEED WATER"')
    parser.add_argument("--phrases", default="phrases.json")
    parser.add_argument("--history", default="history.json")
    args = parser.parse_args()

    screen_width, screen_height = get_screen_size(args.screen_width, args.screen_height)
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")

    pipeline = GazePipeline(args)
    board = CommunicationBoard(args.phrases, args.history, results_dir / f"board_log_{timestamp}.csv", args.task)
    window = "gaze board"
    open_fullscreen_window(window)
    try:
        while True:
            weights = run_calibration(pipeline, window, screen_width, screen_height)
            board.recalibrate_requested = False
            if run_board(pipeline, window, weights, board, screen_width, screen_height, args.dwell) == "quit":
                break
    except KeyboardInterrupt:
        print("stopped")
    finally:
        if board.task_results:
            task_path = results_dir / f"typing_task_{timestamp}.csv"
            with open(task_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(board.task_results[0].keys()))
                writer.writeheader()
                writer.writerows(board.task_results)
            print(f"saved {task_path}")
        board.close()
        save_timing(pipeline.stage_times, results_dir, timestamp)
        pipeline.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

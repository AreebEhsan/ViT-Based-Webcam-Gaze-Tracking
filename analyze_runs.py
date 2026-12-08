# Summarizes every training run in runs/ (metrics.json files written by train.py).
# Prints the tables and statistics for the report and saves CSVs + figures.
# Usage: python analyze_runs.py            (reads runs/, writes results/run_analysis/)
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

DEIT_COLOR = "#3B6FB6"     # same blue as the draw.io figures
RESNET_COLOR = "#D9682A"   # same orange as the draw.io figures
STANDARD_RECIPE = {"epochs": 10, "lr": 0.0001, "subset": None, "no_pretrained": False}   # the recipe in the report


# 1. Loading the runs

# reads one metrics.json and pulls out the numbers we care about
def load_run(metrics_path):
    with open(metrics_path) as f:
        data = json.load(f)
    run_args = data["args"]
    history = data["history"]
    test_errors = [h["mean_over_subjects"] for h in history]
    best_index = int(np.argmin(test_errors))
    return {
        "name": metrics_path.parent.name,
        "backbone": run_args["backbone"],
        "test_people": sorted(run_args["test"]),
        "args": run_args,
        "epochs": len(history),
        "test_curve": test_errors,                                  # test error per epoch (deg)
        "train_curve": [h["train_l1"] for h in history],            # train L1 per epoch (rad)
        "last_error": test_errors[-1],                              # the number we report
        "best_error": test_errors[best_index],                      # only to show how much picking would flatter
        "best_epoch": best_index + 1,
        "last3_mean": float(np.mean(test_errors[-3:])),             # robustness check
        "last3_std": float(np.std(test_errors[-3:])),               # epoch-to-epoch noise
        "per_person_last": history[-1]["per_subject"],              # person -> error at last epoch
    }


# reads every run folder that has a metrics.json
def load_all_runs(runs_dir):
    runs = []
    for metrics_path in sorted(Path(runs_dir).glob("*/metrics.json")):
        runs.append(load_run(metrics_path))
    return runs


# True if the run used the recipe described in the report (all 10 epochs finished, lr 1e-4, full data, pretrained)
def is_standard_run(run):
    for key, value in STANDARD_RECIPE.items():
        if run["args"].get(key) != value:
            return False
    return run["epochs"] == STANDARD_RECIPE["epochs"]


# 2. Statistics (numpy only, scipy is used if installed)

# exact paired sign-flip test: flips the sign of every difference in all 2^n ways
def sign_flip_p_value(differences):
    n = len(differences)
    observed = abs(np.mean(differences))
    count = 0
    for signs in product([1, -1], repeat=n):
        if abs(np.mean(differences * np.array(signs))) >= observed - 1e-12:
            count += 1
    return count / 2 ** n


# paired comparison of two backbones over the same people
def paired_stats(errors_a, errors_b):
    diff = errors_b - errors_a                       # positive = model a is better
    n = len(diff)
    sd = np.std(diff, ddof=1)
    t_stat = np.mean(diff) / (sd / np.sqrt(n))
    result = {"n": n, "mean_diff": np.mean(diff), "sd_diff": sd, "t": t_stat,
              "a_better": int(np.sum(diff > 0)), "b_better": int(np.sum(diff < 0)), "ties": int(np.sum(diff == 0)),
              "near_ties": int(np.sum(np.abs(diff) < 0.005)),   # equal when rounded to 2 decimals
              "pearson_r": float(np.corrcoef(errors_a, errors_b)[0, 1]),
              "sign_flip_p": sign_flip_p_value(diff) if n <= 20 else float("nan")}
    try:
        from scipy import stats
        result["t_p"] = stats.ttest_rel(errors_b, errors_a).pvalue
        result["wilcoxon_p"] = stats.wilcoxon(errors_b, errors_a).pvalue
        low, high = stats.t.interval(0.95, n - 1, loc=np.mean(diff), scale=sd / np.sqrt(n))
        result["ci95"] = (low, high)
    except ImportError:
        result["t_p"] = result["wilcoxon_p"] = float("nan")
        result["ci95"] = (float("nan"), float("nan"))
    return result


# 3. Printing

# one line per run: what was held out, last vs best epoch, noise
def print_run_table(runs):
    print("\n=== ALL RUNS (last epoch is the reported number) ===")
    print(f"{'run':<34}{'epochs':>7}{'last':>8}{'best (ep)':>12}{'last3 mean':>12}{'last3 sd':>10}{'train L1':>10}")
    for r in runs:
        print(f"{r['name']:<34}{r['epochs']:>7}{r['last_error']:>8.2f}"
              f"{r['best_error']:>8.2f} ({r['best_epoch']:>2}){r['last3_mean']:>12.2f}"
              f"{r['last3_std']:>10.2f}{r['train_curve'][-1]:>10.4f}")


# summary of one backbone's LOPO folds
def print_backbone_summary(name, errors, runs):
    best = [r["best_error"] for r in runs]
    print(f"{name:<8} mean {np.mean(errors):.2f}  sd {np.std(errors, ddof=1):.2f}  median {np.median(errors):.2f}  "
          f"range {np.min(errors):.2f} to {np.max(errors):.2f}  | best-epoch mean {np.mean(best):.2f} "
          f"(picking epochs would lower it by {np.mean(errors) - np.mean(best):.2f})  "
          f"| mean last-3-epoch sd {np.mean([r['last3_std'] for r in runs]):.2f}")


# 4. Figures

# per-person paired dot plot, people sorted by DeiT error
def plot_per_person(people, deit_errors, resnet_errors, out_path):
    import matplotlib.pyplot as plt
    order = np.argsort(deit_errors)
    y = np.arange(len(people))
    fig, ax = plt.subplots(figsize=(3.3, 3.6))
    for row, i in enumerate(order):
        ax.plot([deit_errors[i], resnet_errors[i]], [row, row], color="#BBBBBB", lw=1, zorder=1)  # gap line
    ax.scatter(deit_errors[order], y, s=22, color=DEIT_COLOR, label="DeiT-Small", zorder=2)
    ax.scatter(resnet_errors[order], y, s=22, color=RESNET_COLOR, label="ResNet-50", zorder=2)
    ax.axvline(np.mean(deit_errors), color=DEIT_COLOR, lw=0.8, ls="--")      # LOPO means
    ax.axvline(np.mean(resnet_errors), color=RESNET_COLOR, lw=0.8, ls="--")
    ax.set_yticks(y, [people[i] for i in order], fontsize=7)
    ax.set_xlabel("held-out angular error (deg)", fontsize=8)
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="x", color="#EEEEEE", lw=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


# test error per epoch: mean over LOPO folds with the min-max band
def plot_learning_curves(deit_runs, resnet_runs, out_path):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    for runs, color, label in [(deit_runs, DEIT_COLOR, "DeiT-Small"), (resnet_runs, RESNET_COLOR, "ResNet-50")]:
        curves = np.array([r["test_curve"] for r in runs])
        epochs = np.arange(1, curves.shape[1] + 1)
        ax.fill_between(epochs, curves.min(0), curves.max(0), color=color, alpha=0.12, lw=0)
        ax.plot(epochs, curves.mean(0), color=color, lw=2, label=label)
    ax.set_xlabel("epoch", fontsize=8)
    ax.set_ylabel("test angular error (deg)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(color="#EEEEEE", lw=0.6)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


# 5. Main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results/run_analysis")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_runs = load_all_runs(args.runs)
    print(f"found {len(all_runs)} runs in {args.runs}")
    print_run_table(all_runs)

    # 5a. every run as a CSV
    with open(out_dir / "all_runs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "backbone", "test_people", "epochs", "lr", "standard_recipe", "last_error",
                         "best_error", "best_epoch", "last3_mean", "last3_std", "final_train_l1"])
        for r in all_runs:
            writer.writerow([r["name"], r["backbone"], " ".join(r["test_people"]), r["epochs"], r["args"].get("lr"),
                             is_standard_run(r), f"{r['last_error']:.4f}", f"{r['best_error']:.4f}", r["best_epoch"],
                             f"{r['last3_mean']:.4f}", f"{r['last3_std']:.4f}", f"{r['train_curve'][-1]:.5f}"])

    # 5b. keep only runs that used the report's recipe; list the rest so nothing is mixed in silently
    runs = [r for r in all_runs if is_standard_run(r)]
    skipped = [r for r in all_runs if not is_standard_run(r)]
    if skipped:
        print("\n=== SKIPPED (not the report's recipe) ===")
        for r in skipped:
            a = r["args"]
            print(f"{r['name']:<34} epochs {r['epochs']} lr {a.get('lr')} subset {a.get('subset')} "
                  f"no_pretrained {a.get('no_pretrained')}")

    # 5c. multi-person runs (the 3-fold split), grouped by held-out set
    multi = [r for r in runs if len(r["test_people"]) > 1]
    if multi:
        print("\n=== MULTI-PERSON SPLITS ===")
        for r in multi:
            print(f"{r['backbone']:<8}{' '.join(r['test_people']):<40}{r['last_error']:.2f}")

    # 5d. LOPO: one held-out person per run, paired by person
    lopo = {(r["backbone"], r["test_people"][0]): r for r in runs if len(r["test_people"]) == 1}
    people = sorted({p for _, p in lopo if ("deit", p) in lopo and ("resnet", p) in lopo})
    if not people:
        print("\nno complete DeiT/ResNet LOPO pairs found")
        return
    deit_runs = [lopo[("deit", p)] for p in people]
    resnet_runs = [lopo[("resnet", p)] for p in people]
    deit_errors = np.array([r["last_error"] for r in deit_runs])
    resnet_errors = np.array([r["last_error"] for r in resnet_runs])

    print(f"\n=== LOPO ({len(people)} people with both backbones) ===")
    print_backbone_summary("DeiT", deit_errors, deit_runs)
    print_backbone_summary("ResNet", resnet_errors, resnet_runs)

    s = paired_stats(deit_errors, resnet_errors)
    print(f"\nResNet minus DeiT: mean {s['mean_diff']:.2f} deg (sd {s['sd_diff']:.2f}), "
          f"95% CI {s['ci95'][0]:.2f} to {s['ci95'][1]:.2f}")
    print(f"paired t({s['n'] - 1}) = {s['t']:.2f}, p = {s['t_p']:.4f} | Wilcoxon p = {s['wilcoxon_p']:.4f} | "
          f"exact sign-flip p = {s['sign_flip_p']:.4f}")
    print(f"DeiT better for {s['a_better']}, ResNet better for {s['b_better']}, exact ties {s['ties']}, "
          f"equal at 2 decimals {s['near_ties']}")
    print(f"per-person correlation between backbones: r = {s['pearson_r']:.2f} "
          f"(high r = the same people are hard for both models)")

    # 5e. does the conclusion change if we use other ways of picking the number?
    for label, key in [("best epoch", "best_error"), ("mean of last 3 epochs", "last3_mean")]:
        a = np.array([r[key] for r in deit_runs])
        b = np.array([r[key] for r in resnet_runs])
        check = paired_stats(a, b)
        print(f"robustness ({label}): DeiT {a.mean():.2f} vs ResNet {b.mean():.2f}, "
              f"DeiT better for {check['a_better']}/{check['n']}, t-test p = {check['t_p']:.4f}")

    # 5f. per-person table and figures
    with open(out_dir / "lopo_per_person.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["person", "deit", "resnet", "resnet_minus_deit"])
        for p, a, b in zip(people, deit_errors, resnet_errors):
            writer.writerow([p, f"{a:.4f}", f"{b:.4f}", f"{b - a:.4f}"])
    print("\nperson  DeiT  ResNet  diff")
    for p, a, b in sorted(zip(people, deit_errors, resnet_errors), key=lambda t: t[2] - t[1], reverse=True):
        print(f"{p:<7}{a:>5.2f}{b:>8.2f}{b - a:>+7.2f}")

    try:
        plot_per_person(people, deit_errors, resnet_errors, out_dir / "lopo_per_person.png")
        plot_learning_curves(deit_runs, resnet_runs, out_dir / "lopo_learning_curves.png")
        print(f"\nsaved CSVs and figures (png + pdf) to {out_dir}")
    except ImportError:
        print(f"\nmatplotlib not installed: saved CSVs only to {out_dir}")


if __name__ == "__main__":
    main()

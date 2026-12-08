# Compares the two supporting experiments with the original 3-fold runs.
# ResNet-50 and DeiT-Small at lr 3e-4 (learning-rate check) and DeiT-Small without ImageNet pretraining.
# Usage: python compare_ablations.py
import json
from pathlib import Path

import numpy as np
from scipy import stats

FOLDS = ["p00-p01-p02-p03-p04", "p05-p06-p07-p08-p09", "p10-p11-p12-p13-p14"]
CONFIGS = [  # (label, runs folder, backbone)
    ("DeiT pretrained, lr 1e-4", "runs", "deit"),
    ("ResNet pretrained, lr 1e-4", "runs", "resnet"),
    ("ResNet pretrained, lr 3e-4", "runs_resnet_lr3e-4", "resnet"),
    ("DeiT from scratch, lr 1e-4", "runs_deit_scratch", "deit"),
    ("DeiT pretrained, lr 3e-4", "runs_deit_lr3e-4", "deit"),
]


# 1. Loading

# reads one fold's metrics.json and checks which settings it actually used
def load_fold(runs_folder, backbone, fold):
    path = Path(runs_folder) / f"{backbone}_test-{fold}" / "metrics.json"
    with open(path) as f:
        data = json.load(f)
    run_args = data["args"]
    history = data["history"]
    return {
        "path": str(path),
        "lr": run_args["lr"],
        "no_pretrained": run_args["no_pretrained"],
        "epochs_done": len(history),
        "subset": run_args["subset"],
        "last_error": history[-1]["mean_over_subjects"],                 # the reported number
        "best_error": min(h["mean_over_subjects"] for h in history),     # only as a check
        "per_person": history[-1]["per_subject"],                         # person -> error at last epoch
    }


# 2. Paired test between two configurations over the same 15 people

def compare(label_a, people_a, label_b, people_b):
    people = sorted(people_a)
    a = np.array([people_a[p] for p in people])
    b = np.array([people_b[p] for p in people])
    diff = b - a                                           # positive = a is better
    print(f"\n{label_a}  vs  {label_b}")
    print(f"  mean {a.mean():.2f} vs {b.mean():.2f} deg | difference (b - a) {diff.mean():+.2f} deg")
    print(f"  a better for {int((diff > 0).sum())}, b better for {int((diff < 0).sum())} of {len(people)} people")
    print(f"  paired t-test p = {stats.ttest_rel(b, a).pvalue:.4f} | Wilcoxon p = {stats.wilcoxon(b, a).pvalue:.4f}")


# 3. Main

def main():
    results = {}
    print("=== SETTINGS CHECK (read from each metrics.json) ===")
    for label, runs_folder, backbone in CONFIGS:
        folds = [load_fold(runs_folder, backbone, fold) for fold in FOLDS]
        people = {}
        for fold in folds:
            people.update(fold["per_person"])
            print(f"{fold['path']:<58} lr {fold['lr']:<7} no_pretrained {str(fold['no_pretrained']):<6} "
                  f"epochs {fold['epochs_done']:<3} subset {fold['subset']}  last {fold['last_error']:.2f}  "
                  f"best {fold['best_error']:.2f}")
        results[label] = people

    print("\n=== MEAN OVER 15 PEOPLE (last epoch) ===")
    for label, people in results.items():
        print(f"{label:<28} {np.mean(list(people.values())):.2f} deg  ({len(people)} people)")

    compare("ResNet pretrained, lr 1e-4", results["ResNet pretrained, lr 1e-4"],
            "ResNet pretrained, lr 3e-4", results["ResNet pretrained, lr 3e-4"])
    compare("DeiT pretrained, lr 1e-4", results["DeiT pretrained, lr 1e-4"],
            "ResNet pretrained, lr 3e-4", results["ResNet pretrained, lr 3e-4"])
    compare("DeiT pretrained, lr 1e-4", results["DeiT pretrained, lr 1e-4"],
            "DeiT from scratch, lr 1e-4", results["DeiT from scratch, lr 1e-4"])
    compare("DeiT pretrained, lr 1e-4", results["DeiT pretrained, lr 1e-4"],
            "DeiT pretrained, lr 3e-4", results["DeiT pretrained, lr 3e-4"])
    compare("DeiT pretrained, lr 3e-4", results["DeiT pretrained, lr 3e-4"],
            "ResNet pretrained, lr 3e-4", results["ResNet pretrained, lr 3e-4"])


if __name__ == "__main__":
    main()

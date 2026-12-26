"""Choose the pipeline with the rule written before the results were known.

    python ml/benchmark/select_pipeline.py

1. Drop the methods that need more than 8 GB of GPU memory.
2. Take the best mean LPIPS on test B.
3. If a faster method is not significantly different (paired Wilcoxon test,
   p >= 0.05), take the faster one.

The rule does not say which prompt to use, so the choice is made three times: with
the box, with the click, and with the mean of both.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

if __name__ == "__main__":  # started as a script: make `ml` importable
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.benchmark.run_benchmark import METHODS, read_results

MAX_VRAM_MB = 8 * 1024
ALPHA = 0.05


def paired_p_value(a, b):
    """Wilcoxon test on the photos that both methods finished."""
    pairs = pd.concat([a, b], axis=1).dropna()
    difference = pairs.iloc[:, 0] - pairs.iloc[:, 1]
    # Identical results: there is no difference to test.
    return 1.0 if (difference == 0).all() else float(wilcoxon(difference).pvalue)


def select(rows, prompts=("box", "click")):
    """Apply the rule to the lines of ONE machine. Return (choice, table)."""
    if rows["hardware"].nunique() != 1:
        raise ValueError("Speeds can only be compared on one machine.")
    names = [m for m in METHODS if METHODS[m] and m in set(rows["method"])]
    rows = rows[(rows["test"] == "B") & rows["prompt"].isin(prompts)]
    lpips = rows.pivot_table(index="image_id", columns="method", values="lpips")
    groups = rows.groupby("method")
    table = pd.DataFrame(
        {
            "lpips": lpips.mean(),
            "total_ms": groups["total_ms"].median(),
            "peak_vram_mb": groups["peak_vram_mb"].max(),
        }
    ).loc[names]
    allowed = table[~(table["peak_vram_mb"] > MAX_VRAM_MB)]
    best = allowed["lpips"].idxmin()
    table["p_vs_best"] = [paired_p_value(lpips[best], lpips[m]) for m in names]
    # The best method is always in this list: it equals itself (p = 1).
    equal = [m for m in allowed.index if table.loc[m, "p_vs_best"] >= ALPHA]
    return table.loc[equal, "total_ms"].idxmin(), table


def main():
    parser = argparse.ArgumentParser(description="Apply the selection rule.")
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--results", type=Path, default=root / "results")
    args = parser.parse_args()
    rows = read_results(args.results)
    # Use the machine that ran the most methods.
    hardware = rows.groupby("hardware")["method"].nunique().idxmax()
    rows = rows[rows["hardware"] == hardware]
    print("Machine:", hardware)
    for prompts in (("box", "click"), ("box",), ("click",)):
        choice, table = select(rows, prompts)
        print(f"\nPrompt: {' + '.join(prompts)}")
        print(table.to_string(float_format=lambda v: f"{v:.4g}"))
        print("Choice:", choice)


if __name__ == "__main__":
    main()

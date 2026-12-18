''' 24 -- Paired masking comparison of the second model against eHYDRA (reads the per_dataset.csv written by 05, no GPU needed).

Place at <repo>/scripts/review_response/24_paired_masking_second_model.py

05 reports each explainer's top-minus-random gap with its own CI. That does not say whether two explainers differ. This script pairs them per dataset:
  centred eMiniRocket vs eHYDRA, plain eMiniRocket vs eHYDRA, centred eMiniRocket vs amplitude, eHYDRA vs amplitude
for the flip gap and the score-drop gap, with bootstrap CI over datasets, two-sided Wilcoxon and Holm over the 8 tests.

Usage:  python scripts/review_response/24_paired_masking_second_model.py --csv outputs/review_response/05_minirocket_v2/per_dataset.csv
'''
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as C  # noqa: E402

PAIRS = [("eMiniRocket_centred", "eHYDRA"), ("eMiniRocket", "eHYDRA"), ("eMiniRocket_centred", "amplitude"), ("eHYDRA", "amplitude")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="outputs/review_response/05_minirocket_v2/per_dataset.csv")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    df = pd.read_csv(C.resolve_path(a.csv))
    rows = []
    for x, y in PAIRS:
        for m, lab in (("flip", "flip gap"), ("drop", "score-drop gap")):
            cx, cy = f"gap_{m}_{x}", f"gap_{m}_{y}"
            if cx not in df or cy not in df:
                continue
            d = (df[cx] - df[cy]).dropna().values
            mean_, lo, hi = C.bootstrap_ci(d)
            rows.append({"a": x, "b": y, "metric": lab, "diff_a_minus_b": mean_, "ci_lo": lo, "ci_hi": hi, "p": C.wilcoxon_p(d), "n_datasets": len(d),
                         "a_wins": int((d > 0).sum()), "b_wins": int((d < 0).sum())})
    R = pd.DataFrame(rows)
    R["p_holm"] = C.holm(R["p"].values)
    out = Path(a.out) if a.out else C.resolve_path(a.csv).parent / "paired_masking.csv"
    R.to_csv(out, index=False)
    with pd.option_context("display.width", 200):
        print(R.round(4).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

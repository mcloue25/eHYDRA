# review_response toolkit

## 1. Where to store the files  (repo root = the folder containing main.py, classes/, scripts/, utils/)

Unzip `review_response.zip` and copy into the repo. Nothing existing is modified.

    classes/fast_projection.py                  -> <repo>/classes/fast_projection.py
    classes/fast_eval.py                        -> <repo>/classes/fast_eval.py
    classes/minirocket_lite.py                  -> <repo>/classes/minirocket_lite.py
    classes/models/optimised_hydra.py           -> <repo>/classes/models/optimised_hydra.py   (UPDATED: back up the old one first: cp classes/models/optimised_hydra.py classes/models/optimised_hydra.py.bak)
    scripts/review_response/*.py  (11 files)    -> <repo>/scripts/review_response/       (new folder)

    cd ~/masters/semester-3/thesis/eHYDRA
    unzip -o ~/Downloads/review_response.zip -d /tmp/rr
    cp /tmp/rr/review_response/classes/*.py classes/
    mkdir -p scripts/review_response && cp /tmp/rr/review_response/scripts/review_response/*.py scripts/review_response/

## 2. Commands (run from the repo root, in the environment where eHYDRA runs). Always start with --quick.

All scripts default to TF32 OFF (see 06 / the self-test diagnostic). Add --tf32 to reproduce the default behaviour of your original GPU runs.
Dataset choice (all scripts): default = 38-dataset subset; --all-datasets = archive; --datasets A B C; --quick = small smoke test.
Finished work is cached; add --force to recompute.

| step | purpose | command | main outputs (in outputs/review_response/<dir>/) |
|---|---|---|---|
| 00 | verify the fast tools match your code (MUST say all checks passed) | `python scripts/review_response/00_selftest.py --datasets GunPoint Coffee PickupGestureWiimoteZ ACSF1` | console |
| 01 | Point 1: naive / untrained baselines | `python scripts/review_response/01_naive_baselines.py --quick` then without `--quick` | 01_baselines/baselines_table.tex, baselines_summary.csv, baselines_gap.pdf |
| 02 | Point 2: projection approximation | `python scripts/review_response/02_projection_fidelity.py --quick` then without `--quick` | 02_fidelity/fidelity_table.tex, report.md |
| 03 | Point 3: CIs, effect sizes, Holm, seeds, TF32 on/off | `python scripts/review_response/03_stats_and_seeds.py --from-csv outputs/saliency/masking/hydra_samples.csv --model HYDRA` (existing results, seconds) and `python scripts/review_response/03_stats_and_seeds.py --n-seeds 5 --compare-tf32` | 03_stats/stats_family.tex, stats_headline.csv, tf32_effect.csv, report.md |
| 04 | Point 4: real-data figure for the main text | `python scripts/review_response/04_real_data_figure.py` (add `--pick-flip` for an instructive example) | 04_figure/real_data_saliency.pdf, caption_suggestion.txt |
| 05 | Point 5: MiniRocket-style second model | `python scripts/review_response/05_second_model_minirocket.py --quick --with-hydra` then without `--quick`, optionally `--check-accuracy` | 05_minirocket/minirocket_table.tex, report.md |
| 06 | Point 6: hardware / software / TF32 statement | `python scripts/review_response/06_reproducibility_report.py --parity` | 06_repro/environment.json, repro_statements.tex |
| 07 | Point 6: reconcile inconsistent numbers (ONE command per run directory) | `python scripts/review_response/07_audit_reported_numbers.py --deletion-csv outputs/saliency/captum_comparison_tshap_full128 --output-dir outputs/review_response/07_audit_tshap_full128 --fa-hindsight "$(find outputs -name fa_hindsight_selection.csv \| head -1)"` and again with `captum_comparison_full128` | 07_audit/audit_report.md |
| 08 | Point 7: why F1S~ is weak | `python scripts/review_response/08_f1s_diagnosis.py --quick` then `--all-datasets` | 08_f1s/report.md, f1s_variants_table.tex |
| 09 | supervisor question: AALTD24 transform + SparseScaler + RidgeCV | `python scripts/review_response/09_transform_speed_aaltd24.py --with-aeon` | 09_transform_speed/verdict.txt, pipelines_summary.csv |
| 10 | speed: explanation time | `python scripts/review_response/10_explain_speed.py` | 10_explain_speed/speed_explain_table.tex, speed_explain_sentences.txt |

classes/*.py and _common.py are libraries, not run directly.

Full record of what was tested, results and conclusions: REVIEW_RESPONSE_LOG.md

## 3. What was verified where
Self-test (00): 21/21 on your RTX machine (TF32 off). All other scripts: run end to end only on small CPU tests in a sandbox (bundled datasets GunPoint,
ItalyPowerDemand, PickupGestureWiimoteZ), which prove the code paths and outputs work but say nothing about results. Real results need your GPU runs.
Script 07 was tested on a synthetic file shaped like captum_deletion_samples.csv, not on your real file.

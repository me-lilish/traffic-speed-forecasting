# Review findings

## Codex status
OpenAI Codex CLI 0.149.0 is installed and logged in (ChatGPT account). The read-only
review was launched with:

```
codex exec --sandbox read-only --skip-git-repo-check -C <project> -o reports/codex/codex_review_1.md "<CODEX_REVIEW_PROMPT.md>"
```

It **failed immediately** with: "You've hit your usage limit … try again at Nov 26th, 2026"
(see `reports/codex/codex_review_1.log`). **Codex has not reviewed this code.** The full
brief is in `CODEX_REVIEW_PROMPT.md`, ready to run once quota is available.

## Self-review (Claude Code, standing in for Codex)
Each finding below was verified by running code, not by reading alone.

| # | Severity | Location | Finding | Status |
|---|---|---|---|---|
| 1 | High | `src/predict.py` `predict_speed`, `src/feature_engineering.py` | Inference crashed with `TypeError` on `np.log1p(None)` when a numeric input (Volume) was missing. Caught by `tests/verify.py`. | **Fixed**: numeric inputs are coerced to NaN and imputed by the trained pipeline. Re-verified, 45/45 checks pass. |
| 2 | Medium | Dataset B (data) | 70 of 202 test rows exactly repeat a historical row at the same weekday and time, which inflates the test score. | **Mitigated**: metrics on the 132 non-repeated rows are reported (R² 0.789, MAE 1.885), along with a "same time last week" reference baseline. |
| 3 | Medium | `src/config.py` (B) | `Hour_Of_Day` disagrees with the timestamp in 52% of rows. | **Fixed by design**: the column is excluded and time features are re-derived from the timestamp. |
| 4 | Medium | Dataset A | `Traffic_Condition` is threshold-derived from speed, so it leaks the target. | **Excluded**. The leakage demo (validation only, never used for selection) shows R² 0.21. |
| 5 | Medium | app and plot labels | B's unit was shown as "unspecified", and the source never says km/h. | **Fixed**: the `unit_short` label shows "units"; the docs never claim km/h for B. |
| 6 | Low | Reports | Test R² (0.887) is far higher than validation R² (0.49) and could be misread as luck or leakage. | **Explained**: test-period speed std is 8.9 vs 5.9; MAE is similar (1.75 vs 2.04). MAE is the headline metric. |
| 7 | Low | `src/train.py` `time_series_cv` | TimeSeriesSplit splits on rows, not timestamps. | **No change needed**: all timestamps are unique in both datasets (verified), so folds never share a timestamp. |
| 8 | Low | `run_pipeline.py` | Permutation importance is computed on the test set. | **Accepted**: it runs after model selection and is used only for interpretation; it does not affect any choice. |
| 9 | Low | `src/evaluate.py` | B's MAPE is dominated by the few speeds near zero. | **Documented**: MAPE is reported but not used as a headline; it is computed only when min(\|y\|) ≥ 1. |

Verified as correct:
- The split is strictly chronological with no shared timestamps.
- Preprocessing is fitted inside the Pipeline on training data only.
- The metrics recomputed from the saved predictions match the stored JSON.
- The reloaded model reproduces its predictions exactly.
- Unseen categories and missing inputs are handled.
- Reruns are deterministic: identical metrics on two runs.
- The Streamlit app runs headless (AppTest) for both datasets with no exceptions.

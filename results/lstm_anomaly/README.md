# Notes-method LSTM anomaly study

`protocol.json` fixes the requested percentage-error rule, 1%-100% threshold grid,
zero-count policy, three classical model architectures, source/code hashes and
study allocation. The completed grid has 135 trials: 63 history trials on 0185-E and 72
additional-section trials, each including its own fitting/calibration stages.

- `runs.csv`: one row per completed trial; forecast and anomaly metrics for
  validation/test and both inspector sets, timing, RAM, epoch and threshold data.
- `summary.csv`: mean/min/max across three seeds for each section/model/history.
- `training_days=0`: use all first 70% fitting observations in an additional section;
  this does not mean the model received zero training data.
- `threshold_sweeps.csv`: all 100 validation candidates per trial, with TP/FP/FN/TN,
  precision/recall/F1, accuracy and false-positive diagnostics.
- `training_histories.csv`: training/validation MSE for every epoch and each
  reconstruction/forecast stage. Test errors do not choose checkpoints.
- `persistence_baseline.csv`: same target grid and calibration rule, repeated-last
  count prediction; deterministic and therefore not repeated across seeds.
- `zero_count_diagnostics.csv`: retained zero-count observations and their alert
  burden. `section_coverage.csv`: raw coverage and annotation counts.
- `deployment.json`: a seed-42 checkpoint chosen with validation metrics only.
- `verification.json`: independent replay/arithmetic/chronology audit.
- `test_results.json`, `environment.json`: regression results and software record.

PNG figures show the history study, epoch convergence, validation threshold
trade-off and a predeclared final-seven-day example. Seed ranges are not confidence
intervals. The nine-section sample is exploratory and uses previously examined
historical data; some directions may be geographically related.

Large trial `.pt`states, `.npz`arrays and exact selected point predictions are kept
local. They are produced by the complete run and required by the full verifier.
The public repository contains compact derived results; upstream raw observations
retain their original terms and are acquired using `fetch_data.py`.

See `docs/NOTES_METHOD.md` for exact commands, adaptations and source references.

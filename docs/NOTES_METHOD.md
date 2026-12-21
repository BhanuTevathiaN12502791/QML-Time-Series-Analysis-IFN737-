# LSTM forecast-error anomaly detection

This implements the method requested in the supplied notes: forecast the next
traffic count using only the previous 20 observed quarter-hour counts, then
compare the prediction with the newly observed count. The supplied Word file
remains outside the public repository; its SHA-256 is recorded in the protocol.

## Decision and calibration

The score is `100 * abs(predicted - observed) / observed`. Flag a point when
`score >= X`, where `X` is one of the integers 1 through 100, in percentage units.
Numeric network outputs are clipped to zero counts when negative, matching the
existing physical-count forecaster, before calculating this score.
The equation in the notes uses an inclusive boundary, whereas its illustrative
pseudocode uses a strict boundary. This implementation consistently uses the
equation's inclusive boundary and tests that choice.

Zero observations are retained. When observation and prediction are both zero,
the score is zero. When the observation is zero and prediction is positive, the
extended ratio is positive infinity; every finite threshold flags that point.
`zero_count_diagnostics.csv` exposes the resulting alert burden. This is an
explicit extension of the notes' otherwise undefined zero denominator, not an
epsilon replacement or hidden deletion of low-volume observations.

True positives are flagged labelled anomalies; false positives are flagged
labelled normal points; false negatives are unflagged labelled anomalies; true
negatives are unflagged labelled normal points. The notes' illustrative `else`
must not count correctly unflagged normal points as missed anomalies.

To make the requested trade-off reproducible, choose the grid threshold with
maximum validation F1, then fewer false positives, then a larger threshold.
Only inspector 1 validation labels calibrate it. Freeze that threshold before
evaluating both inspectors' later test labels. Accuracy, precision, recall, F1,
TP/FP/FN/TN, average precision and false-positive rates are exported. No point
adjustment is applied. Precision, recall and F1 use zero when their denominators
are zero; section annotation counts are supplied for interpretation. A threshold at 100% does not demonstrate that the optimum
lies within the grid; no larger thresholds are searched in this requested method.

## Models and source paper

The current companion model uses LSTM(32) followed by a scalar linear output,
Adam 0.001 and batch size 64. This study uses a fixed 40-epoch budget and restores
the best validation-MSE checkpoint; the earlier learning-curve study used
patience-7 stopping. Training/validation histories quantify epoch behaviour.

The classical architectures follow Schetakis et al. (2025),
[Quantum neural networks with data re-uploading for urban traffic time series forecasting](https://doi.org/10.1038/s41598-025-04546-8),
Figures 5, 6 and 8:

- Pretrain a reconstruction autoencoder: encoder LSTM(32) -> dense latent code
  of size 4. The mirrored decoder has a dense layer of size 4 followed by LSTM(32).
- Scenario A: frozen encoder -> dense(16) -> ReLU -> scalar linear output.
- Scenario B: frozen encoder -> four scalar timesteps -> LSTM(4) -> scalar output.

The paper models use Adam 0.0005, batch size 32, 20 reconstruction epochs and
20 forecast epochs. Both heads receive the identical pretrained encoder for a
given section, history and seed. Decoder code repetition, its scalar readout and
the hidden dense ReLU, PyTorch defaults and gradient-norm clipping at 1 are
explicit implementation choices where the article
does not fully specify the source implementation. These are classical topology
reproductions adapted to Melbourne, not a reproduction of the paper's Athens
scores. No quantum layer or data re-uploading is used.

## Experiment and limits

The main history study uses development section 0185-E, 7/14/28/56/84/112/140
calendar days, all three models and seeds 17/42/91. Eight additional final-role
sections are selected deterministically by a hash of their IDs, without new
model-result selection. Those use the entire first 70% of each series, all three
models and the same three seeds. The protocol contains the exact section list,
source hashes and code hashes. There are 135 neural fits in this defined study.

Each section uses chronological 70% fitting, 15% validation and 15% testing.
Scaling and reconstruction fitting use fitting observations only; validation
counts select checkpoints. No window crosses a missing timestamp. Test targets
are identical across models and history sizes within each section. Earlier
observed test readings can form the next input window, as required by rolling
one-step forecasting. Daily averages would aggregate these forecasts and would
not constitute a 24-hour-ahead forecast.

Times and 2ms-sampled process RAM come from serial fresh CPU workers. Library
imports, final test prediction and output writes are excluded from training
cost; validation calibration and autoencoder fitting are included. Short RAM
peaks can be missed by sampling. Three-seed ranges are not confidence intervals.
Each paper-model trial includes independent reconstruction pretraining, even
though its encoder weights match the paired head's encoder. Across 135 trials
there are 90 reconstruction stages and 135 forecast-training stages.

The new evaluation uses nine historical sections and one chronology per section;
it is not the original 117-final-section, three-fold IF benchmark. The data have
been examined previously, and geographically related directions may occur in
the nine-section sample. School/weather exposure labels and verified crash
causes are unavailable in AnoLT. The earlier unlabelled 2025 event study remains
a distinct forecast analysis; its days cannot supply ground-truth anomaly F1.

## Reproduce and use

Install `requirements-forecast.txt`, fetch AnoLT once with `fetch_data.py`, then:

```sh
python lstm_anomaly_study.py --notes-sha256 8c733cfd20e1407801fa11a40b31a23846aafab551da5a9bfa1ff657723a8173
python verify_lstm_anomaly.py
python analyse_lstm_anomaly.py
python build_lstm_anomaly_report.py --out results/lstm_anomaly_report.pdf
python lstm_anomaly_detect.py
```

The study resumes only when protocol and output fingerprints match. Use the
recorded software environment and a new `--out` directory after changing code,
input data, settings or software versions. Fit states and
per-trial arrays remain local; summary CSVs, figures and protocols can be shared.
The verifier needs the complete local trial states/arrays and source CSVs.

`analyse_lstm_anomaly.py` selects one seed-42 checkpoint using validation F1,
false positives and deterministic tie-breaks, then packages it at
`models/lstm_anomaly/0185-E/model.pt`. Test scores do not select it. Run
`lstm_anomaly_detect.py --history data/0185-E.csv --out detections_lstm.csv` to
export decisions. A different section requires its own fit/calibration. For a
generically named input history, pass the matching explicit `--site`.

VS Code supplies separate Run/Debug entries for this detector and a fresh study.
The original IF detector remains available under its existing named entry.

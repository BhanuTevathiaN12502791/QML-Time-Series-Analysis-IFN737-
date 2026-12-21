# Sources and attribution

The implementation and derived evaluation outputs in this repository were prepared for Bhanu Tevathia's IFN737 research project with OpenAI Codex assistance. Quantum integration is a future phase.

## AnoLT data and reference algorithm

- Repository: https://github.com/imaantaheri/AnoLT
- Pinned snapshot: `d2e927425b40235d881905ba6881112bcc017e43`
- Reference scoring definition: the snapshot's `data_to_score/Si-TDD.py`
- Paper: Taheri Sarteshnizi et al. (2026), *On the applicability of time series anomaly detection methods to real-world traffic volume data*, Transportation Research Part C, 184, 105536. https://doi.org/10.1016/j.trc.2026.105536

Raw dataset files, downloaded research papers, historical assignment documents and the upstream Si-TDD script are not redistributed in this Git repository. `fetch_data.py` downloads the frozen CSV snapshot directly from upstream and verifies its hashes. The upstream materials retain their original terms; no new licence over them is asserted here.

The adapted Si-TDD-style implementation uses same-weekday/time-slot kth absolute distance. This project's split/calibration protocol and fallback rules differ from the original reported experiment, so its scores are not presented as an exact replication of published paper scores.

## Dependencies

The implementation uses NumPy, pandas, scikit-learn, joblib, Matplotlib, psutil and threadpoolctl under their respective upstream terms. Their source and documentation are available through the package metadata and official project sites. No dependency source code is vendored here.
## Victorian SCATS event-study sources

The 2025 traffic-signal counts and current traffic-signal inventory are supplied by the Victorian Department of Transport and Planning through Transport Victoria Open Data under Creative Commons Attribution 4.0. Source monthly URLs and exact archive hashes are recorded in `event_data_manifest.json`; site metadata and its inventory date are in `site_100_metadata.json`. Derived event counts/results retain this attribution. No endorsement is implied.

- Traffic counts: https://opendata.transport.vic.gov.au/dataset/traffic-signal-volume-data
- Signal inventory: https://opendata.transport.vic.gov.au/dataset/victorian-traffic-signals
- CC BY 4.0: https://creativecommons.org/licenses/by/4.0/

Public-holiday and school-term date facts are attributed to the Victorian Government. Weather windows are attributed to the Australian Bureau of Meteorology. Exact page URLs and exposure definitions appear in `event_calendar_2025.json` and the final report. The project does not relicense third-party webpages or imply that those markers are ground-truth incident annotations. Cyclone Alfred's documented Queensland/NSW impacts are not assigned to the Melbourne detector.

## Classical neural architecture source

The LSTM autoencoder and classical dense/recurrent forecasting topologies are
based on Figures 5, 6 and 8 of Schetakis et al. (2025), *Quantum neural networks with
data re-uploading for urban traffic time series forecasting*, Scientific Reports
15:19400, https://doi.org/10.1038/s41598-025-04546-8. This repository provides its own
PyTorch implementation and documents the Melbourne-data and training adaptations
in `docs/NOTES_METHOD.md`. The paper's numerical Athens results are not reproduced
or claimed. No quantum layer is implemented in this phase.

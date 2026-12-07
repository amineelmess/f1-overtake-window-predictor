# F1 Overtake Window Predictor
**Team JanusForge** — Owen, Amine, Joshua, Ayobami

Deep learning project predicting whether a Formula 1 driver overtakes the car directly ahead in the next 60 seconds.

## Milestone 1
- Five 2024 races; 17,719 labeled windows; 16 telemetry features.
- PyTorch FNN: 94.65% accuracy, 0.1938 F1, 0.1148 average precision (AP) on São Paulo 2024.
- Original notebook: `milestone1_janusforge.ipynb`. Original scripts and report are unchanged.

## Milestone 2
- OpenF1 historical data for all 70 race sessions in 2023–2025 (22 + 24 + 24).
- 275,025 labeled windows; 11,375 positives. Observations every 10 seconds, with a 60-second prediction horizon.
- 31 common features spanning gap, position, historical gap trends, completed-lap information, tyre age/compound and weather. Historical lookup only; train-only median imputation, missingness indicators and scaling. The original detailed telemetry is available for five races only, so it is not required by the full-scale model.
- Six early 2023 races lack explicit pit records; pit-out lap timestamps are approximate substitutes checked against per-driver stint transition counts. Wider exclusion windows are used, and a recorded-pits-only sensitivity experiment is included.
- Fixed splits: training 42 races / 165,819 windows; validation 3 races / 9,803 windows; test 25 races / 99,403 windows. The entire 2025 season is the primary new test; São Paulo 2024 is retained for historical comparison, not a new holdout.
- Pipeline verification: initial weighted BCE, one-batch overfit, three label shuffles, learning curves. Three comparison baselines, five neural experiments, and one sensitivity run.
- Best neural model by validation AP: E2 (gap, position, gap trends and completed-lap features). On the 2025 test: AP 0.4466, F1 0.4788, precision 0.4276, recall 0.5441. Validation-selected gap baseline AP 0.2373. Race-cluster bootstrap 95% AP interval: [0.3760, 0.5086]. E3 and E4 have higher test AP, but were not chosen by the validation rule. São Paulo results did not improve over the original MS1 FNN.

## Run Milestone 2
1. Open `milestone2_janusforge.ipynb` in Google Colab.
2. Select Runtime → Run all. CPU works; GPU is optional.
3. The notebook clones this repository, rebuilds the processed dataset from the committed `data/2023`, `data/2024`, `data/2025` CSVs, runs verification and training, then exports `milestone2_report_artifacts.zip`. No manual data uploads or OpenF1 API requests.

The repository must contain both `preprocess_ms2.py` and `finalize_ms2.py` beside the notebook. The notebook uses the packages available in standard Colab (Python, pandas >= 2.2, NumPy, scikit-learn >= 1.4, PyTorch, Matplotlib, joblib). It records package versions, seed and git revision. For fresh local preprocessing from the repository root:

```bash
python finalize_ms2.py
```

This produces `data/processed_ms2/` (train/val/test CSVs, manifest, counts, feature lists and fingerprints). Generated outputs need not be committed.

## Limitations
Labels are provisional event-based labels; overlapping windows are not distinct overtakes. Future information is used only for retrospective eligibility/labeling, not inputs; the task is conditional offline prediction, not a live deployment. Stint starting age and compound are assumed available at lap start. Weighted scores are not calibrated probabilities. Missing detailed car telemetry prevents a fair full-scale comparison to the MS1 16-feature FNN or a car-telemetry GRU.

Results above come from a completed CPU run using the supplied raw-data archive; a fresh Colab run on the committed repository is the final submission check. Results can vary slightly across software versions or CPU/GPU backends.

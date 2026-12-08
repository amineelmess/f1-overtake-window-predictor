# F1 Overtake Window Predictor

**Team JanusForge — Owen, Amine, Joshua, Ayobami**

Deep Learning — AIT Budapest

A deep learning project that predicts whether a Formula 1 driver will overtake the car directly ahead within the next 60 seconds using historical race information and car telemetry.

## Milestone 1

The initial model was developed using five races from the 2024 Formula 1 season.

- 17,719 labeled prediction windows.
- 16 input features.
- Feedforward neural network implemented in PyTorch.
- Test average precision: 0.1148.
- Test F1 score: 0.1938.
- Test accuracy: 94.65%.

The original notebook, preprocessing scripts, and report are included in the repository.

## Milestone 2

Milestone 2 expands the dataset to three complete Formula 1 seasons and evaluates different feature sets, training configurations, and neural network architectures.

### Dataset

The data was collected using the OpenF1 API.

- 70 races from 2023, 2024, and 2025.
- 1,397 driver telemetry files.
- 49,125,363 raw telemetry observations.
- 274,974 labeled prediction windows.
- 11,368 positive examples.
- Approximately 3 GB of raw data.

Predictions are made at 10-second intervals using the preceding 30 seconds of telemetry and a prediction horizon of 60 seconds.

### Data Splits

Races are assigned entirely to one partition to prevent race-level data leakage.

| Split | Races | Windows | Positives |
|---|---:|---:|---:|
| Training | 42 | 165,772 | 7,429 |
| Validation | 3 | 9,803 | 297 |
| Testing | 25 | 99,399 | 3,642 |
| Total | 70 | 274,974 | 11,368 |

The 2025 season is used as the primary test set. São Paulo 2024 is retained for comparison with Milestone 1.

### Features

The models use different combinations of:

- Driver position and gap to the car ahead.
- Historical gap changes.
- Completed-lap performance.
- Tyre compound and tyre age.
- Weather conditions.
- Speed, throttle, braking, RPM, and DRS.
- Relative speed between the two cars.

The complete feature set contains 45 aggregate features. The GRU model additionally uses 30-second telemetry sequences for both drivers.

### Models and Results

Average precision (AP) is the primary evaluation metric because the dataset is highly imbalanced.

| Model | Description | Validation AP | 2025 Test AP | 2025 Test F1 |
|---|---|---:|---:|---:|
| B0 | Majority baseline | 0.0303 | 0.0370 | 0.0000 |
| B1 | Gap baseline | 0.2551 | 0.2373 | 0.3057 |
| B2 | Logistic regression | 0.2685 | 0.3852 | 0.4222 |
| E0 | MS1-style FNN | 0.2939 | 0.2378 | 0.3029 |
| E1 | FNN with expanded training data | 0.3768 | 0.2732 | 0.3418 |
| E2 | FNN with race-context features | 0.2765 | 0.4828 | 0.4735 |
| E3 | FNN with context and telemetry | 0.3115 | 0.4647 | 0.4711 |
| E4 | Regularized FNN | 0.3041 | 0.4462 | 0.4561 |
| E5 | GRU with aggregate features | 0.2887 | 0.4576 | 0.4952 |

E1 was selected based on validation AP. However, it underperformed logistic regression on the 2025 test set. E2 achieved the highest observed test AP, while E5 achieved the highest test F1 score.

### Pipeline Verification

- Four preprocessing unit tests.
- Initial loss verification.
- Single-batch overfitting test with 100% accuracy.
- Label shuffling experiments using three random seeds.
- Training and validation learning curves.
- Race-cluster bootstrap confidence intervals.
- Confusion matrices and error analysis.

## Running the Project

1. Open `milestone2_janusforge.ipynb` in Google Colab.
2. Select a GPU runtime.
3. Select **Runtime → Run all**.

The notebook automatically retrieves the dataset from this repository, preprocesses the data, trains the models, evaluates their performance, and exports the results.

No manual dataset downloads, Google Drive authentication, API keys, or external preprocessing scripts are required.

The notebook uses Python, Pandas, NumPy, PyTorch, scikit-learn, and Matplotlib.

## Repository Structure

- `data/` — Complete race data and car telemetry for 2023–2025.
- `milestone1_janusforge.ipynb` — Initial implementation.
- `milestone2_janusforge.ipynb` — Complete Milestone 2 implementation.
- `preprocess_all_races.py` — Milestone 1 preprocessing.
- `finalize_dataset.py` — Milestone 1 feature engineering.
- `MS1_PDF_Report.pdf` — Milestone 1 report.
- `LICENSE` — Project license.


## Data Source

[OpenF1 API](https://openf1.org/)
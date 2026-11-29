# DriveHealth: Comparative Fault Diagnosis Using Classical vs Deep Learning Methods

CS5998 Capstone, Master of Data Science & Artificial Intelligence, University of Moratuwa.

DriveHealth is a two-stage diagnostic pipeline for electric-vehicle drivetrain faults:
1. ML models predict the fault class (normal, motor, inverter, battery) from sensor readings.
2. A knowledge base maps the predicted fault to its likely cause and a recommended action,
   with a confidence-based fallback that refers uncertain cases to a technician.

![Architecture](docs/architecture_diagram.png)

## Repository structure
- `notebooks/` : EDA, models and pipeline demo (`01_eda.ipynb`)
- `src/` : reusable preprocessing code
- `data/` : data documentation (see `data/README.md`)
- `docs/` : architecture diagram
- `reports/` : result tables

## How to reproduce
1. Open `notebooks/01_eda.ipynb` in Google Colab.
2. Choose a GPU runtime (T4), then run all cells. Data is downloaded automatically.
3. Random seed 42. Hardware used: Google Colab, Tesla T4.

## Models compared
Logistic Regression (baseline), Random Forest, XGBoost, an MLP, and an Autoencoder
anomaly detector trained on normal data only.

## Results
Final test-set results are in `reports/final_test_comparison.csv`.

## Limitations
The NEV dataset is clean and its classes are well separated, so scores are very high.
A noise-robustness test and a second, more imbalanced dataset (AI4I) are planned for the final report.

# Hockey Team Performance Analysis & Prediction

End-to-end Data Science semester project (**BSEFall23 – Data Science**) scraping historical NHL team-season statistics (1990–2011) from [Scrape This Site](https://www.scrapethissite.com/pages/forms/), performing EDA and leakage-free preprocessing, and comparing Regression and Classification models with chronological validation.

## Group Members
- **bsef23m524** — Muhammad Haseeb
- **bsef23m526** — Abdullah
- **bsef23m542** — Muhammad Usman Tariq
- **bsef23m546** — Muhammad Zubair

## Repository Structure
- `01_scrape_hockey_data.py` — Scrapes 582 team-season records (`data/hockey_teams_raw.csv`).
- `02_introduce_missing_data.py` — Creates controlled ~5% MCAR missing-data working copy (`data/hockey_teams_missing_5pct.csv`).
- `preprocessing_pipeline.py` — Chronological `Year` split (`1990–2007` train / `2008–2011` test) and leakage-free `scikit-learn` `ColumnTransformer`.
- `03_eda_and_preprocessing.ipynb` — Missingness, duplicates, skewness/Yeo-Johnson, IQR outliers, correlations, and class balance.
- `04_regression_modeling.ipynb` — Task A: Predicting `Wins` (Linear Regression, Decision Tree, Random Forest).
- `05_classification_modeling.ipynb` — Task B: Predicting `Team_Status` (`Win % >= 0.500`; Logistic Regression, Decision Tree, Random Forest).
- `06_advanced_techniques.ipynb` — Iterative Imputation (`IterativeImputer`) and Model Interpretation (Permutation Importance & Partial Dependence Plots).
- `Final_Report.pdf` & `Final_Report.docx` — Complete project report with tables and figures.

## Key Results (Test Seasons: 2008–2011)
- **Regression (Best — Random Forest + Iterative Imputation):** `RMSE = 2.82 wins`, `R² = 0.8278` (baseline median imputation: `RMSE = 3.16`, `R² = 0.7843`).
- **Classification (Best — Logistic Regression + Iterative Imputation & Feature Pruning):** `Accuracy = 90.83%`, `ROC-AUC = 0.9669` (baseline median imputation: `Accuracy = 87.50%`, `ROC-AUC = 0.9599`).

## Quick Start
```bash
pip install requests beautifulsoup4 pandas numpy matplotlib seaborn scikit-learn scipy jupyter nbconvert
python 01_scrape_hockey_data.py
python 02_introduce_missing_data.py
jupyter nbconvert --to notebook --execute --inplace 03_eda_and_preprocessing.ipynb 04_regression_modeling.ipynb 05_classification_modeling.ipynb 06_advanced_techniques.ipynb
```

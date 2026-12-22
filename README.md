# Startup Funding Predictor

Predicts how much total funding a startup is likely to raise from its sector, location, founding year and number of funding rounds, using 31,318 Crunchbase startups. Includes a fine-tuned GLiNER model that extracts deal facts from funding-news sentences.

**Live app:** https://startup-funding-predictor.streamlit.app/

Data Bootcamp, NYU Stern, Fall 2026 · Final project

**Intended users:** a VC analyst sizing up a new deal, or a founder benchmarking a raise against peers.

## Key results

| Model | Test RMSE (log10 $) | Test R² | Typical miss |
|---|---|---|---|
| Baseline (always guess the average) | 1.017 | 0.000 | 10.4x |
| Linear regression | 0.770 | 0.426 | 5.9x |
| Random forest (200 trees) | **0.753** | **0.452** | **5.7x** |

- The random forest is the best model. 5-fold cross-validation gives the same R² (0.452 ± 0.007), and half of test startups are predicted within 3x of their actual total.
- **Funding rounds (44%)** and **founding year (36%)** drive most of the random forest's predictions. Without the number of rounds, R² drops to **0.295**.
- Holding location, year and rounds fixed, **Clean Technology raises 2.35x**, Health Care 1.84x and Biotechnology 1.81x what an "Other" startup raises; Social Media raises 0.59x.
- **GLiNER add-on:** a fine-tuned GLiNER model extracts company, amount, date, sector and city from funding sentences with **F1 0.992** on sentence templates held out from training, against 0.951 for zero-shot GLiNER and 0.681 for hand-written rules.

Full metric tables are in [`results/`](startup-funding-predictor/results).

## Data

Kaggle, [Startup Investments (Crunchbase)](https://www.kaggle.com/datasets/arindam235/startup-investments-crunchbase), file `investments_VC.csv`: 54,294 startups x 39 columns, data up to about 2014. One row = one startup. After cleaning, 31,318 startups founded 1990 to 2014 remain.

- **Target:** log10(`funding_total_usd`), so a few billion-dollar raises don't dominate the error.
- **Features:** `market` (top 15 + Other), `country_code` (top 10 + Other), `region` (top 20 + Other), `founded_year`, `funding_rounds`.
- **Excluded:** per-round amounts (`seed`, `venture`, `round_A`, ...) because they sum to the target, and `status` because it is an outcome.

## Method

1. **EDA** ([`01_eda.ipynb`](startup-funding-predictor/notebooks/01_eda.ipynb)): cleaning and five charts (log transform, sector, country, founding year, rounds).
2. **Modeling** ([`02_modeling.ipynb`](startup-funding-predictor/notebooks/02_modeling.ipynb), full write-up): 80/20 train/test split; baseline, linear regression and random forest compared on RMSE and R²; 5-fold cross-validation; feature importance; robustness check without `funding_rounds`; sector multipliers.
3. **GLiNER add-on** ([`03_gliner_extraction.ipynb`](startup-funding-predictor/notebooks/03_gliner_extraction.ipynb)): 1,100 labeled funding sentences generated from Crunchbase rows; rule baseline vs zero-shot vs fine-tuned GLiNER; 3 sentence templates held out to test generalization.
4. **App** ([`app.py`](startup-funding-predictor/app.py)): Streamlit page that predicts funding from dropdowns, plus a sector explorer.

## How to run

```bash
git clone https://github.com/luong-duy-nguyen/StartUp-Funding-Predictor.git
cd StartUp-Funding-Predictor/startup-funding-predictor
pip install -r requirements.txt

# App
streamlit run app.py

# Notebooks (the raw Kaggle file downloads to data/raw/ on first run)
jupyter notebook notebooks/
```

Notebook 3 also needs `pip install gliner==0.2.30 accelerate`. A GPU is optional.

## Repository structure

```
StartUp-Funding-Predictor/
├── README.md
└── startup-funding-predictor/
    ├── app.py                  # Streamlit app
    ├── requirements.txt
    ├── src/                    # reusable code imported by the notebooks
    │   ├── data_prep.py        # download and cleaning
    │   ├── modeling.py         # pipelines, metrics, feature importance
    │   ├── plots.py            # shared chart style
    │   └── ner/                # GLiNER add-on: sentences, rule baseline, scoring, fine-tuning
    ├── notebooks/
    │   ├── 01_eda.ipynb
    │   ├── 02_modeling.ipynb   # full write-up
    │   └── 03_gliner_extraction.ipynb
    ├── data/clean_data.csv     # cleaned modeling table used by the app
    ├── figures/                # charts used in the presentation
    └── results/                # metric tables saved by the notebooks
```

## Limitations

- The data ends around 2014, so there are no AI-era startups and funding levels have shifted since.
- `funding_rounds` is partly an outcome; without it, R² is 0.295.
- 42% of rows were dropped for missing funding or founding year, and 62% of the remaining startups are US-based.
- GLiNER was tested on template-generated sentences; real news articles are messier, so real-world accuracy will be lower.

## Team

Jayden Lee, Luong Nguyen, Ayushmaan Mukherjee

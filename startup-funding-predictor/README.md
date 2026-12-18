# Startup Funding Predictor (Crunchbase) + GLiNER Deal Extraction

**Question:** Based on a startup's sector, location and founding year, how much total funding is it likely to raise?
**Who uses it:** a VC analyst sizing up a new deal, or a founder benchmarking a raise against peers.

Data Bootcamp (NYU Stern), Fall 2026 · Final project

## Key findings
- A **random forest** predicts total funding with a test **R² of 0.452** (linear regression: 0.426; always-guess-the-average baseline: 0). A typical prediction is off by about **5.7x**, vs **10.4x** for the baseline. 5-fold cross-validation gives the same scores (0.452 ± 0.007).
- **Funding rounds (44%)** and **founding year (36%)** drive most predictions. Without the number of rounds, R² drops to **0.295**.
- Capital-heavy sectors raise more: holding everything else fixed, **Clean Technology raises 2.35x**, Health Care 1.84x and Biotechnology 1.81x what an "Other" startup raises; Social Media raises 0.59x.
- **Add-on:** a fine-tuned **GLiNER** model pulls company, amount, date, sector and city out of funding sentences with **F1 0.992**, vs 0.951 for zero-shot GLiNER and 0.681 for hand-written rules, including on sentence patterns it never saw in training.

## Data
Kaggle, [Startup Investments (Crunchbase)](https://www.kaggle.com/datasets/arindam235/startup-investments-crunchbase), `investments_VC.csv`: 54,294 startups x 39 columns, up to about 2014. After cleaning: **31,318 startups** founded 1990 to 2014. One row = one startup.
- **Target:** log10(`funding_total_usd`)
- **Features:** `market` (top 15 + Other), `country_code` (top 10 + Other), `region` (top 20 + Other), `founded_year`, `funding_rounds`
- **Not used:** per-round money columns (`seed`, `venture`, `round_A`, ...) because they add up to the target, and `status` because it's an outcome.

## Method
1. **EDA** (`notebooks/01_eda.ipynb`): cleaning, 5 charts (log transform, sector, country, founding year, rounds).
2. **Modeling** (`notebooks/02_modeling.ipynb`, full write-up): 80/20 split, baseline → linear regression → random forest (200 trees), RMSE + R², 5-fold CV, feature importance, robustness check without `funding_rounds`, sector multipliers.
3. **GLiNER add-on** (`notebooks/03_gliner_extraction.ipynb`): 1,100 labeled funding sentences built from Crunchbase rows; rules vs zero-shot vs fine-tuned GLiNER; 3 sentence templates held out to test generalization.
4. **App** (`app.py`): Streamlit page to predict funding from dropdowns, plus a sector explorer.

## Limits
- Data ends around 2014: no AI-era startups.
- `funding_rounds` is partly an outcome (see the robustness check).
- 42% of rows dropped for missing funding or founding year; 62% of startups are US-based.
- GLiNER test sentences are synthetic; real news is messier.

## Repository layout
```
├── README.md
├── requirements.txt
├── app.py                      # Streamlit app
├── src/                        # reusable code (imported by the notebooks)
│   ├── data_prep.py            # download + cleaning
│   ├── modeling.py             # pipelines, metrics, feature importance
│   ├── plots.py                # shared chart style
│   └── ner/                    # GLiNER add-on: sentences, rule baseline, scoring, fine-tuning
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_modeling.ipynb       # full write-up
│   └── 03_gliner_extraction.ipynb
├── data/clean_data.csv         # cleaned modeling table (raw file is downloaded automatically)
├── figures/                    # charts used in the presentation
└── results/                    # metric tables saved by the notebooks
```

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/          # run 01, then 02, then 03
streamlit run app.py
```
**In Colab:** `!git clone https://github.com/[USERNAME]/[REPO].git`, then `%cd [REPO]`, then `%pip install -r requirements.txt`, then open each notebook. Notebook 03 runs in about 1 minute on a Colab GPU (Runtime → Change runtime type → T4 GPU), or about 8 minutes on CPU.

## Team
[Names and who did what]

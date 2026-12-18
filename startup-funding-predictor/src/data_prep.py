"""Download and clean the Crunchbase startup investments data.

Plain English: this file gets the raw spreadsheet and tidies it up so
every row is one startup with usable numbers. The notebooks import these
functions instead of repeating the cleaning code.
"""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd

KAGGLE_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "arindam235/startup-investments-crunchbase"
)


def download_data(data_dir="data/raw"):
    """Download the Kaggle zip (if needed) and return the path to investments_VC.csv."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "investments_VC.csv"
    if not csv_path.exists():
        zip_path, _ = urlretrieve(KAGGLE_URL, data_dir / "startup-investments.zip")
        with ZipFile(zip_path) as archive:
            archive.extract("investments_VC.csv", path=data_dir)
    return csv_path


def load_raw(csv_path):
    """Read the raw CSV. The file is latin-1 encoded and some column names have spaces."""
    df = pd.read_csv(csv_path, encoding="latin-1")
    df.columns = df.columns.str.strip()
    return df


def parse_amount(value):
    """Turn ' 17,50,000 ' into 1750000.0. Returns None for blanks and '-'."""
    text = str(value).replace(",", "").strip()
    return float(text) if text.isdecimal() else None


def clean_for_ner(df):
    """(GLiNER add-on) Keep startups that have every field needed for the funding sentences."""
    out = df.copy()
    out = out.dropna(subset=["name"])
    for col in ["name", "market", "city", "status", "first_funding_at"]:
        out[col] = out[col].astype("string").str.strip()

    out["funding_usd"] = out["funding_total_usd"].map(parse_amount)
    out["first_funding_date"] = pd.to_datetime(
        out["first_funding_at"], format="%Y-%m-%d", errors="coerce"
    )

    keep = (
        out["name"].str.len().gt(0)
        & out["status"].isin(["operating", "acquired", "closed"])
        & out["funding_usd"].gt(0)
        & out["market"].notna()
        & out["city"].notna()
        & out["first_funding_date"].between("1990-01-01", "2015-12-31")
    )
    out = out.loc[keep].drop_duplicates(subset="name").reset_index(drop=True)

    columns = [
        "name", "market", "city", "country_code", "status",
        "funding_usd", "funding_rounds", "first_funding_date", "founded_year",
    ]
    return out[columns]


TOP_N_MARKETS = 15
TOP_N_COUNTRIES = 10
TOP_N_REGIONS = 20
MIN_FOUNDED_YEAR = 1990


def keep_top(series, n, other="Other"):
    """Keep the n most common values and replace everything else with 'Other'."""
    top = series.value_counts().index[:n]
    return series.where(series.isin(top), other)


def clean_for_regression(df):
    """Build the modeling table for the funding predictor.

    One row = one startup. Target = log10 of total funding in US dollars.
    Features = market (sector), country, region, founded year, funding rounds.
    """
    out = df.dropna(subset=["name"]).copy()
    out["funding_usd"] = out["funding_total_usd"].map(parse_amount)
    out = out.dropna(subset=["funding_usd", "founded_year"])
    out = out[out["funding_usd"] > 0]
    out = out[out["founded_year"] >= MIN_FOUNDED_YEAR]

    for col in ["market", "country_code", "region"]:
        out[col] = out[col].astype("string").str.strip().fillna("Unknown")

    out["market"] = keep_top(out["market"], TOP_N_MARKETS)
    out["country_code"] = keep_top(out["country_code"], TOP_N_COUNTRIES)
    out["region"] = keep_top(out["region"], TOP_N_REGIONS)
    out["founded_year"] = out["founded_year"].astype(int)
    out["funding_rounds"] = out["funding_rounds"].astype(int)
    out["log_funding"] = np.log10(out["funding_usd"])

    columns = ["name", "market", "country_code", "region", "founded_year",
               "funding_rounds", "funding_usd", "log_funding"]
    return out[columns].drop_duplicates(subset="name").reset_index(drop=True)

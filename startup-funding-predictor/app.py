"""Streamlit app: Startup Funding Predictor.

Run locally:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src import modeling
from src.plots import money

st.set_page_config(page_title="Startup Funding Predictor", layout="wide")


@st.cache_data
def load_data():
    # Look for the data next to app.py, so the app works from any folder.
    return pd.read_csv(Path(__file__).parent / "data" / "clean_data.csv")


@st.cache_resource
def train_model(df):
    """Train the random forest once when the app starts (takes a few seconds)."""
    model = modeling.make_models()["Random forest"]
    model.fit(df[modeling.FEATURES], df[modeling.TARGET])
    return model


df = load_data()
model = train_model(df)

st.title("Startup Funding Predictor")
st.caption("Random forest trained on 31,318 Crunchbase startups (data up to about 2014). "
           "Estimates are rough: a typical prediction is off by about 5.7x.")

page = st.sidebar.radio("Page", ["Predict", "Explore by sector"])

if page == "Predict":
    col1, col2 = st.columns(2)
    with col1:
        market = st.selectbox("Sector", sorted(df["market"].unique()))
        country = st.selectbox("Country", sorted(df["country_code"].unique()),
                               index=sorted(df["country_code"].unique()).index("USA"))
        region = st.selectbox("Region", sorted(df["region"].unique()),
                              index=sorted(df["region"].unique()).index("Other"))
    with col2:
        year = st.slider("Founded year", int(df["founded_year"].min()), int(df["founded_year"].max()), 2010)
        rounds = st.slider("Funding rounds so far", 1, 10, 1)

    row = pd.DataFrame([{"market": market, "country_code": country, "region": region,
                         "founded_year": year, "funding_rounds": rounds}])
    log_pred = model.predict(row[modeling.FEATURES])[0]
    st.metric("Predicted total funding", money(10 ** log_pred))
    st.write(f"Likely range (within 3x): {money(10 ** (log_pred - np.log10(3)))} to "
             f"{money(10 ** (log_pred + np.log10(3)))}")

    peers = df[(df["market"] == market) & (df["funding_rounds"] == rounds)]
    if len(peers):
        st.write(f"For comparison: {len(peers):,} {market} startups with {rounds} round(s) "
                 f"had a median of {money(peers['funding_usd'].median())}.")
else:
    sectors = st.multiselect("Sectors", sorted(df["market"].unique()),
                             default=["Biotechnology", "Software", "E-Commerce"])
    view = df[df["market"].isin(sectors)] if sectors else df
    st.subheader("Median total funding by founding year")
    grouped = view.groupby(["founded_year", "market"])["funding_usd"]
    # Hide years with fewer than 10 startups in a sector, where one company can swing the median.
    chart = grouped.median().unstack().where(grouped.count().unstack() >= 10)
    chart.index = chart.index.astype(str)
    st.line_chart(chart / 1e6, y_label="Median funding ($M)")
    st.subheader("Summary")
    summary = view.groupby("market")["funding_usd"].agg(startups="count", median="median")
    summary["median"] = summary["median"].map(money)
    st.dataframe(summary)

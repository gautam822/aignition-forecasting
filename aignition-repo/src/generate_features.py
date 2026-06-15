"""
generate_features.py
--------------------
Reads raw channel CSV files from DATA_DIR and produces a features.parquet
file consumed by predict.py.

Expected files in DATA_DIR (same schema as the provided sample data):
  - google_ads_campaign_stats.csv
  - meta_ads_campaign_stats.csv
  - bing_campaign_stats.csv   (also accepts 'microsoft_ads_campaign_stats.csv')

Output columns in features.parquet:
  channel, month, revenue, spend, roas,
  revenue_mean_3m, spend_mean_3m, roas_mean_3m,
  revenue_std_3m, season_index, campaign_type (for Google rows)
"""

import argparse
import os
import glob
import pandas as pd
import numpy as np

# ── seasonality index derived from 29 months of historical data (Jan 2024–May 2026)
SEASON_IDX = {
    1: 0.5387, 2: 0.6332, 3: 0.6716, 4: 0.7584,
    5: 0.7345, 6: 0.2887, 7: 0.3607, 8: 0.3703,
    9: 0.4782, 10: 0.6709, 11: 2.4987, 12: 3.9961,
}

# ── budget elasticity coefficients per channel
ELASTICITY = {"Google": 0.70, "Meta": 0.65, "Bing": 0.50}


def find_file(data_dir: str, patterns: list[str]) -> str | None:
    """Return the first file in data_dir that matches any of the glob patterns."""
    for pat in patterns:
        matches = glob.glob(os.path.join(data_dir, pat))
        if matches:
            return matches[0]
    return None


def load_google(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["segments_date"])
    df["spend"] = df["metrics_cost_micros"] / 1_000_000
    df["revenue"] = df["metrics_conversions_value"]
    df["channel"] = "Google"
    df["campaign_type"] = df["campaign_advertising_channel_type"]
    return df[["date", "channel", "campaign_type", "campaign_name", "spend", "revenue"]]


def load_meta(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date_start"])
    df["revenue"] = df["conversion"]
    df["channel"] = "Meta"
    df["campaign_type"] = df["campaign_name"].str.extract(r"^([^_]+)")
    return df[["date", "channel", "campaign_type", "campaign_name", "spend", "revenue"]]


def load_bing(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["TimePeriod"])
    df["revenue"] = df["Revenue"]
    df["spend"] = df["Spend"]
    df["channel"] = "Bing"
    df["campaign_type"] = df.get("CampaignType", pd.Series("SEARCH", index=df.index))
    df["campaign_name"] = df.get("CampaignName", pd.Series("Unknown", index=df.index))
    return df[["date", "channel", "campaign_type", "campaign_name", "spend", "revenue"]]


def monthly_agg(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily rows to monthly totals per channel."""
    df = df.copy()
    df["month"] = df["date"].dt.to_period("M")
    monthly = (
        df.groupby(["channel", "month"])
        .agg(revenue=("revenue", "sum"), spend=("spend", "sum"))
        .reset_index()
    )
    monthly["month_str"] = monthly["month"].astype(str)
    monthly["roas"] = (monthly["revenue"] / monthly["spend"]).replace(
        [np.inf, -np.inf], 0
    )
    return monthly


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add 3-month rolling mean/std features per channel."""
    df = df.sort_values(["channel", "month_str"]).copy()
    for col in ["revenue", "spend", "roas"]:
        df[f"{col}_mean_3m"] = (
            df.groupby("channel")[col]
            .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
        )
    df["revenue_std_3m"] = (
        df.groupby("channel")["revenue"]
        .transform(lambda x: x.shift(1).rolling(3, min_periods=1).std().fillna(
            x.shift(1).rolling(3, min_periods=1).mean() * 0.15
        ))
    )
    return df


def add_season_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month_num"] = df["month"].apply(lambda p: p.month)
    df["season_index"] = df["month_num"].map(SEASON_IDX).fillna(1.0)
    df["elasticity"] = df["channel"].map(ELASTICITY).fillna(0.6)
    return df


def campaign_type_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Monthly revenue/spend/roas by channel + campaign_type."""
    raw = raw.copy()
    raw["month"] = raw["date"].dt.to_period("M")
    ct = (
        raw.groupby(["channel", "campaign_type", "month"])
        .agg(ct_revenue=("revenue", "sum"), ct_spend=("spend", "sum"))
        .reset_index()
    )
    ct["month_str"] = ct["month"].astype(str)
    ct["ct_roas"] = (ct["ct_revenue"] / ct["ct_spend"]).replace(
        [np.inf, -np.inf], 0
    )
    return ct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--out", default="features.parquet")
    args = parser.parse_args()

    data_dir = args.data_dir

    # ── locate files (flexible naming)
    google_path = find_file(data_dir, ["google_ads*.csv", "google*.csv"])
    meta_path   = find_file(data_dir, ["meta_ads*.csv", "meta*.csv", "facebook*.csv"])
    bing_path   = find_file(data_dir, ["bing*.csv", "microsoft*.csv", "msft*.csv"])

    dfs = []
    if google_path:
        print(f"  Loading Google: {google_path}")
        dfs.append(load_google(google_path))
    else:
        print("  WARNING: Google Ads file not found — skipping.")

    if meta_path:
        print(f"  Loading Meta: {meta_path}")
        dfs.append(load_meta(meta_path))
    else:
        print("  WARNING: Meta Ads file not found — skipping.")

    if bing_path:
        print(f"  Loading Bing: {bing_path}")
        dfs.append(load_bing(bing_path))
    else:
        print("  WARNING: Bing Ads file not found — skipping.")

    if not dfs:
        raise FileNotFoundError(
            f"No channel CSV files found in {data_dir}. "
            "Expected google_ads*.csv, meta_ads*.csv, bing*.csv"
        )

    raw = pd.concat(dfs, ignore_index=True)

    # exclude partial current month
    raw = raw[raw["date"] < pd.Timestamp.today().replace(day=1)]

    # channel-level monthly features
    monthly = monthly_agg(raw)
    monthly = add_rolling_features(monthly)
    monthly = add_season_index(monthly)

    # campaign-type features (joined back)
    ct = campaign_type_features(raw)

    # save both frames to parquet (two keys in same file via separate files)
    monthly.to_parquet(args.out, index=False)
    ct_path = args.out.replace(".parquet", "_campaign_types.parquet")
    ct.to_parquet(ct_path, index=False)

    print(f"  Features written: {args.out}  ({len(monthly)} rows)")
    print(f"  Campaign-type features: {ct_path}  ({len(ct)} rows)")


if __name__ == "__main__":
    main()

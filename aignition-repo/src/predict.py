"""
predict.py
----------
Loads the pickled forecasting model and produces probabilistic revenue and
ROAS predictions for 30 / 60 / 90-day windows across all channels.

Usage:
    python src/predict.py \
        --features features.parquet \
        --model pickle/model.pkl \
        --output output/predictions.csv

Output columns (predictions.csv):
    forecast_window_days,
    channel,
    budget_usd_per_month,
    revenue_p10, revenue_p50, revenue_p90,
    roas_p10,    roas_p50,    roas_p90,
    blended_revenue_p10, blended_revenue_p50, blended_revenue_p90,
    blended_roas_p10,    blended_roas_p50,    blended_roas_p90,
    season_multiplier
"""

import argparse
import os
import pickle
import numpy as np
import pandas as pd

# ── Z-scores for the confidence intervals we expose
Z_SCORES = {80: 1.28, 90: 1.645, 95: 1.96}
DEFAULT_CONFIDENCE = 90

# ── Seasonality index (month → multiplier vs annual mean)
SEASON_IDX = {
    1: 0.5387, 2: 0.6332, 3: 0.6716, 4: 0.7584,
    5: 0.7345, 6: 0.2887, 7: 0.3607, 8: 0.3703,
    9: 0.4782, 10: 0.6709, 11: 2.4987, 12: 3.9961,
}

FORECAST_WINDOWS = [30, 60, 90]


def get_season_multiplier(days: int) -> float:
    """Average seasonality index across the forecast window starting today."""
    import datetime
    start = datetime.date.today()
    month = start.month
    remaining = days
    total_idx = 0.0
    total_months = 0.0
    while remaining > 0:
        import calendar
        dim = calendar.monthrange(start.year, month)[1]
        portion = min(remaining, dim)
        total_idx += (SEASON_IDX.get(month, 1.0)) * (portion / dim)
        total_months += portion / dim
        remaining -= portion
        month = month % 12 + 1
    return total_idx / total_months if total_months > 0 else 1.0


def forecast_channel(
    channel: str,
    baseline_revenue: float,
    baseline_spend: float,
    revenue_std: float,
    elasticity: float,
    budget: float,
    days: int,
    confidence: int = DEFAULT_CONFIDENCE,
) -> dict:
    """Return P10/P50/P90 revenue and ROAS for one channel + window."""
    months = days / 30.0
    z = Z_SCORES.get(confidence, 1.645)
    season_mult = get_season_multiplier(days)

    budget_ratio = budget / baseline_spend if baseline_spend > 0 else 1.0
    revenue_mult = (budget_ratio ** elasticity) * season_mult
    base_rev = baseline_revenue * revenue_mult * months
    std_total = revenue_std * np.sqrt(months) * max(budget_ratio ** elasticity, 0.1)

    p10 = max(0.0, base_rev - z * std_total)
    p50 = base_rev
    p90 = base_rev + z * std_total
    spend_total = budget * months

    return {
        "revenue_p10": round(p10, 2),
        "revenue_p50": round(p50, 2),
        "revenue_p90": round(p90, 2),
        "roas_p10": round(p10 / spend_total, 4) if spend_total > 0 else 0,
        "roas_p50": round(p50 / spend_total, 4) if spend_total > 0 else 0,
        "roas_p90": round(p90 / spend_total, 4) if spend_total > 0 else 0,
        "spend_total": round(spend_total, 2),
        "season_multiplier": round(season_mult, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="features.parquet")
    parser.add_argument("--model",    default="./pickle/model.pkl")
    parser.add_argument("--output",   default="./output/predictions.csv")
    parser.add_argument("--confidence", type=int, default=DEFAULT_CONFIDENCE)
    args = parser.parse_args()

    # ── load model (contains baseline stats + elasticity per channel)
    print(f"  Loading model: {args.model}")
    with open(args.model, "rb") as f:
        model = pickle.load(f)

    # ── load features
    print(f"  Loading features: {args.features}")
    features = pd.read_csv(args.features) if args.features.endswith(".csv") \
               else pd.read_parquet(args.features)

    # ── get baseline stats from model
    baselines = model["baselines"]        # {channel: {avg_revenue, avg_spend, revenue_std}}
    elasticities = model["elasticities"]  # {channel: float}
    budgets = model["default_budgets"]    # {channel: float}  — per month

    rows = []
    for window in FORECAST_WINDOWS:
        season_mult = get_season_multiplier(window)
        blended_p10 = blended_p50 = blended_p90 = 0.0
        blended_spend = 0.0

        for channel, bl in baselines.items():
            budget = budgets.get(channel, bl["avg_spend"])
            fc = forecast_channel(
                channel=channel,
                baseline_revenue=bl["avg_revenue"],
                baseline_spend=bl["avg_spend"],
                revenue_std=bl["revenue_std"],
                elasticity=elasticities.get(channel, 0.65),
                budget=budget,
                days=window,
                confidence=args.confidence,
            )
            rows.append({
                "forecast_window_days": window,
                "channel": channel,
                "budget_usd_per_month": budget,
                **fc,
            })
            blended_p10 += fc["revenue_p10"]
            blended_p50 += fc["revenue_p50"]
            blended_p90 += fc["revenue_p90"]
            blended_spend += fc["spend_total"]

        # blended row
        rows.append({
            "forecast_window_days": window,
            "channel": "ALL_CHANNELS",
            "budget_usd_per_month": round(blended_spend / (window / 30), 2),
            "revenue_p10": round(blended_p10, 2),
            "revenue_p50": round(blended_p50, 2),
            "revenue_p90": round(blended_p90, 2),
            "roas_p10": round(blended_p10 / blended_spend, 4) if blended_spend > 0 else 0,
            "roas_p50": round(blended_p50 / blended_spend, 4) if blended_spend > 0 else 0,
            "roas_p90": round(blended_p90 / blended_spend, 4) if blended_spend > 0 else 0,
            "spend_total": round(blended_spend, 2),
            "season_multiplier": round(season_mult, 4),
        })

    out_df = pd.DataFrame(rows)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    out_df.to_csv(args.output, index=False)
    print(f"  Predictions written: {args.output}  ({len(out_df)} rows)")
    print(out_df[["forecast_window_days", "channel", "revenue_p50", "roas_p50"]].to_string(index=False))


if __name__ == "__main__":
    main()

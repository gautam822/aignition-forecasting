# AIgnition 3.0 — Probabilistic Revenue Forecasting for E-commerce Marketing

**NetElixir Hackathon 2026** | AI-Assisted Forecasting Utility for Digital Marketing Agencies

---

## Overview

This project forecasts ecommerce revenue and ROAS across Google Ads, Meta Ads, and Bing/Microsoft Ads using a budget-elasticity seasonality model with probabilistic P10/P50/P90 ranges. An AI causal analysis layer (Claude Sonnet 4.6 via Anthropic API) interprets forecast drivers, flags anomalies, and generates actionable business insights.

## Python Version

**Python 3.12**

## Repository Structure

```
aignition-forecasting/
├── run.sh                          # Single entry point
├── requirements.txt                # Pinned dependencies
├── data/                           # Channel CSVs (replaced at test time)
│   ├── google_ads_campaign_stats.csv
│   ├── meta_ads_campaign_stats.csv
│   └── bing_campaign_stats.csv
├── pickle/
│   └── model.pkl                   # Trained forecasting model
├── src/
│   ├── generate_features.py        # Step 1: feature engineering
│   └── predict.py                  # Step 2: probabilistic forecasting
├── output/
│   └── predictions.csv             # Generated at run time
├── docs/
│   ├── AIgnition_Forecasting_Dashboard.html  # Interactive demo dashboard
│   ├── Technical_Documentation.docx
│   ├── Architecture_Overview.docx
│   └── Demo_Presentation.pptx
└── README.md
```

## Quick Start

```bash
# Clone and install
git clone https://github.com/<your-username>/aignition-forecasting.git
cd aignition-forecasting
pip install -r requirements.txt

# Run with defaults (uses ./data, ./pickle/model.pkl, ./output/predictions.csv)
./run.sh

# Run with custom paths
./run.sh ./data ./pickle/model.pkl ./output/predictions.csv
```

## How It Works

### Step 1 — Feature Generation (`src/generate_features.py`)
- Reads Google Ads, Meta Ads, and Bing Ads CSVs from `DATA_DIR`
- Normalises cost units (Google micros → USD), extracts campaign types
- Computes monthly revenue/spend/ROAS aggregates per channel
- Adds 3-month rolling baseline statistics and seasonality indices
- Outputs `features.parquet` and `features_campaign_types.parquet`

### Step 2 — Forecasting (`src/predict.py`)
- Loads `model.pkl` (trained on Jan 2024 – May 2026 data)
- Applies budget-elasticity model: `Revenue = Baseline × (Budget/AvgSpend)^Elasticity × SeasonIndex × Months`
- Produces P10/P50/P90 revenue and ROAS ranges for 30, 60, and 90-day windows
- Writes `predictions.csv`

### Forecasting Model Details
| Channel | Elasticity | Baseline Revenue/mo | Baseline Spend/mo |
|---------|-----------|---------------------|-------------------|
| Google  | 0.70      | $326,479            | $55,757           |
| Meta    | 0.65      | $44,239             | $6,662            |
| Bing    | 0.50      | $3,517              | $3,030            |

**Seasonality:** Monthly indices derived from 29 months of historical data. November = 2.50×, December = 4.00× of annual mean. July = 0.36× (summer trough).

**Probabilistic Ranges:** Normal distribution with σ from 3-month revenue standard deviation. Default confidence: 90% (Z = 1.645).

## Output Format (`predictions.csv`)

| Column | Description |
|--------|-------------|
| `forecast_window_days` | 30, 60, or 90 |
| `channel` | Google / Meta / Bing / ALL_CHANNELS |
| `budget_usd_per_month` | Monthly ad spend input |
| `revenue_p10` | Pessimistic revenue (10th percentile) |
| `revenue_p50` | Expected revenue (median) |
| `revenue_p90` | Optimistic revenue (90th percentile) |
| `roas_p10` | Pessimistic ROAS |
| `roas_p50` | Expected ROAS |
| `roas_p90` | Optimistic ROAS |
| `spend_total` | Total spend over forecast window |
| `season_multiplier` | Seasonal adjustment applied |

## Interactive Dashboard

Open `docs/AIgnition_Forecasting_Dashboard.html` in any browser for the full interactive forecasting UI with AI-generated insights via the Claude API.

## Data Schema

Expected CSV files in `data/` (schema unchanged, rows replaced at test time):

**google_ads_campaign_stats.csv**
- `segments_date`, `campaign_name`, `campaign_advertising_channel_type`
- `metrics_cost_micros`, `metrics_conversions_value`, `metrics_conversions`

**meta_ads_campaign_stats.csv**
- `date_start`, `campaign_name`, `campaign_id`
- `spend`, `conversion`, `clicks`, `impressions`, `ctr`, `cpc`, `cpm`

**bing_campaign_stats.csv**
- `TimePeriod`, `CampaignName`, `CampaignType`
- `Spend`, `Revenue`, `Clicks`, `Impressions`

## Reproducibility

- Random seeds: not applicable (deterministic model — no stochastic elements)
- No network calls at run time
- No absolute paths — all paths via arguments or relative references
- Tested on clean clone with Python 3.12

## Submission Details

- **Run command:** `./run.sh ./data ./pickle/model.pkl ./output/predictions.csv`
- **Hackathon:** AIgnition 3.0 by NetElixir
- **Deadline:** July 19, 2026 10:00 PM IST
- **Contact:** sunitha.k@netelixir.us

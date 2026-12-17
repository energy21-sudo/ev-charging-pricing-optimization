# %% 1. Imports and configuration

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports" / "figures"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 150)

df = pd.read_csv(
    DATA_DIR / "charging_network.csv",
    parse_dates=["timestamp"]
)

print(df.shape)
print(df.head())
print(df.info())
print(df.describe().round(2))

# %% 2. Network KPIs

total_revenue = df["revenue"].sum()
total_ebitda = df["ebitda"].sum()
total_kwh = df["kwh_sold"].sum()
total_sessions = df["sessions"].sum()

kpis = pd.Series({
    "Revenue (EUR)": total_revenue,

    "EBITDA (EUR)": total_ebitda,

    "EBITDA margin (%)":
        100 * total_ebitda / total_revenue,

    "Electricity sold (GWh)":
        total_kwh / 1e6,

    "Total sessions":
        total_sessions,

    "Revenue per session (EUR)":
        total_revenue / total_sessions,

    "Realised selling price (EUR/kWh)":
        total_revenue / total_kwh,

    "Contribution per kWh (EUR)":
        df["contribution_margin"].sum() / total_kwh,

    "Average energy utilization (%)":
        100 * df["energy_utilization"].mean()
})

print("\nNETWORK KPIs")
print(kpis.round(2))


# %% 3. Country performance

country_summary = df.groupby("country").agg(
    stations=("station_id", "nunique"),
    sessions=("sessions", "sum"),
    kwh_sold=("kwh_sold", "sum"),
    revenue=("revenue", "sum"),
    ebitda=("ebitda", "sum"),
    variable_cost=("variable_cost_total", "sum")
)

country_summary["revenue_per_station"] = (
    country_summary["revenue"]
    / country_summary["stations"]
)

country_summary["ebitda_per_station"] = (
    country_summary["ebitda"]
    / country_summary["stations"]
)

country_summary["ebitda_margin"] = (
    country_summary["ebitda"]
    / country_summary["revenue"]
)

country_summary["realised_price"] = (
    country_summary["revenue"]
    / country_summary["kwh_sold"]
)

country_summary["cost_per_kwh"] = (
    country_summary["variable_cost"]
    / country_summary["kwh_sold"]
)

country_summary = country_summary.sort_values(
    "ebitda_per_station",
    ascending=False
)

print("\nCOUNTRY PERFORMANCE")
print(country_summary.round(2))



# %% 4. Country profitability chart

fig, ax = plt.subplots(figsize=(10, 6))

country_summary["ebitda_per_station"].plot(
    kind="bar",
    ax=ax,
    color="steelblue"
)

ax.set_title("Annual EBITDA per station by country")
ax.set_ylabel("EBITDA per station (€)")
ax.set_xlabel("Country")

ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.2)

plt.tight_layout()

fig.savefig(
    REPORT_DIR / "country_profitability.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# %% 5. Station performance

station_summary = df.groupby(
    ["station_id", "country", "station_type"]
).agg(
    sessions=("sessions", "sum"),
    kwh_sold=("kwh_sold", "sum"),
    revenue=("revenue", "sum"),
    ebitda=("ebitda", "sum"),
    contribution=("contribution_margin", "sum"),
    utilization=("energy_utilization", "mean")
).reset_index()

station_summary["ebitda_margin"] = (
    station_summary["ebitda"]
    / station_summary["revenue"]
)

station_summary["realised_price"] = (
    station_summary["revenue"]
    / station_summary["kwh_sold"]
)

station_summary["contribution_per_kwh"] = (
    station_summary["contribution"]
    / station_summary["kwh_sold"]
)

station_summary["daily_sessions"] = (
    station_summary["sessions"] / 365
)

station_summary = station_summary.sort_values(
    "ebitda",
    ascending=False
)

print("\nTOP 10 STATIONS")
print(station_summary.head(10).round(2))

print("\nBOTTOM 10 STATIONS")
print(station_summary.tail(10).round(2))


# %% 6. Strategic portfolio matrix

fig, ax = plt.subplots(figsize=(11, 7))

for station_type, group in station_summary.groupby(
    "station_type"
):

    ax.scatter(
        group["utilization"] * 100,
        group["ebitda_margin"] * 100,
        label=station_type,
        s=65,
        alpha=0.75
    )

median_utilization = (
    station_summary["utilization"].median() * 100
)

median_margin = (
    station_summary["ebitda_margin"].median() * 100
)

ax.axvline(
    median_utilization,
    linestyle="--",
    color="grey"
)

ax.axhline(
    median_margin,
    linestyle="--",
    color="grey"
)

ax.set_xlabel("Energy utilization (%)")
ax.set_ylabel("EBITDA margin (%)")
ax.set_title("Charging station strategic portfolio")

ax.legend()
ax.grid(alpha=0.15)

plt.tight_layout()

fig.savefig(
    REPORT_DIR / "station_portfolio.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# %% 7. Hourly profitability

hourly_summary = df.groupby("hour").agg(
    sessions=("sessions", "sum"),
    kwh_sold=("kwh_sold", "sum"),
    revenue=("revenue", "sum"),
    variable_cost=("variable_cost_total", "sum"),
    contribution=("contribution_margin", "sum"),
    utilization=("energy_utilization", "mean")
)

hourly_summary["realised_price"] = (
    hourly_summary["revenue"]
    / hourly_summary["kwh_sold"]
)

hourly_summary["cost_per_kwh"] = (
    hourly_summary["variable_cost"]
    / hourly_summary["kwh_sold"]
)

hourly_summary["contribution_per_kwh"] = (
    hourly_summary["contribution"]
    / hourly_summary["kwh_sold"]
)

print("\nHOURLY PERFORMANCE")
print(hourly_summary.round(3))


# %% 8. Hourly unit economics chart

fig, ax = plt.subplots(figsize=(11, 6))

columns = [
    "realised_price",
    "cost_per_kwh",
    "contribution_per_kwh"
]

hourly_summary[columns].plot(
    ax=ax,
    linewidth=2
)

ax.set_xlabel("Hour of day")
ax.set_ylabel("€/kWh")
ax.set_title("Hourly charging unit economics")

ax.set_xticks(range(0, 24, 2))

ax.legend([
    "Realised selling price",
    "Variable cost",
    "Contribution margin"
])

ax.grid(alpha=0.2)

plt.tight_layout()

fig.savefig(
    REPORT_DIR / "hourly_unit_economics.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

# %% 9. Cost and utilization patterns

fig, ax1 = plt.subplots(figsize=(11, 6))

ax1.plot(
    hourly_summary.index,
    hourly_summary["cost_per_kwh"],
    color="firebrick",
    linewidth=2,
    label="Variable cost"
)

ax1.set_ylabel(
    "Variable cost (€/kWh)",
    color="firebrick"
)

ax1.set_xlabel("Hour of day")

ax2 = ax1.twinx()

ax2.plot(
    hourly_summary.index,
    hourly_summary["utilization"] * 100,
    color="steelblue",
    linewidth=2,
    label="Energy utilization"
)

ax2.set_ylabel(
    "Energy utilization (%)",
    color="steelblue"
)

ax1.set_xticks(range(0, 24, 2))

ax1.set_title(
    "Electricity costs and infrastructure utilization"
)

ax1.grid(alpha=0.2)

plt.tight_layout()

fig.savefig(
    REPORT_DIR / "cost_and_utilization.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# %% 10. Daily station-level dataset

df["date"] = df["timestamp"].dt.normalize()

daily = df.groupby(
    ["station_id", "country", "station_type", "date"]
).agg(
    price=("price_per_kwh", "mean"),
    competitor_price=("competitor_price", "mean"),
    sessions=("sessions", "sum"),
    kwh_sold=("kwh_sold", "sum"),
    revenue=("revenue", "sum"),
    ebitda=("ebitda", "sum")
).reset_index()

print(daily.shape)
print(daily.head())

# %% 11. Price and demand relationship

fig, ax = plt.subplots(figsize=(10, 6))

for station_type, group in daily.groupby(
    "station_type"
):

    ax.scatter(
        group["price"],
        group["sessions"],
        label=station_type,
        alpha=0.12,
        s=10
    )

ax.set_xlabel("Charging price (€/kWh)")
ax.set_ylabel("Daily charging sessions")
ax.set_title("Relationship between price and charging demand")

ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()

fig.savefig(
    REPORT_DIR / "price_demand_relationship.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()


# %% 12. Correlation analysis

overall_correlation = daily[
    "price"
].corr(daily["sessions"])

print(
    f"Overall price-demand correlation: "
    f"{overall_correlation:.3f}"
)

print("\nCORRELATION BY STATION TYPE")

for station_type, group in daily.groupby(
    "station_type"
):

    correlation = group["price"].corr(
        group["sessions"]
    )

    print(
        f"{station_type}: {correlation:.3f}"
    )
    
    
    # %% 13. Within-station correlation

daily["price_within"] = (
    daily["price"]
    - daily.groupby("station_id")["price"]
    .transform("mean")
)

daily["sessions_within"] = (
    daily["sessions"]
    - daily.groupby("station_id")["sessions"]
    .transform("mean")
)

within_correlation = daily[
    "price_within"
].corr(daily["sessions_within"])

print(
    f"Within-station correlation: "
    f"{within_correlation:.3f}"
)

# %% 14. Export results

PROCESSED_DIR = ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

country_summary.to_csv(
    PROCESSED_DIR / "country_summary.csv"
)

station_summary.to_csv(
    PROCESSED_DIR / "station_summary.csv",
    index=False
)

hourly_summary.to_csv(
    PROCESSED_DIR / "hourly_summary.csv"
)

daily.to_csv(
    PROCESSED_DIR / "daily_station_data.csv",
    index=False
)


# %% 15. Station composition by country

station_mix = pd.crosstab(
    station_summary["country"],
    station_summary["station_type"]
)

print(station_mix)

print(
    pd.crosstab(
        station_summary["country"],
        station_summary["station_type"],
        normalize="index"
    ).round(2)
)

print("All analytical results exported.")


# %% 16. Investment performance by station

investment_summary = df.groupby(
    ["station_id", "country", "station_type"]
).agg(
    revenue=("revenue", "sum"),
    ebitda=("ebitda", "sum"),
    ebit=("ebit", "sum"),
    capex=("total_capex", "first"),
    annual_rent=("annual_rent", "first"),
    fixed_costs=("fixed_cost", "sum")
).reset_index()

investment_summary["ebitda_margin"] = (
    investment_summary["ebitda"]
    / investment_summary["revenue"]
)

investment_summary["ebitda_to_capex"] = (
    investment_summary["ebitda"]
    / investment_summary["capex"]
)

investment_summary["ebit_to_capex"] = (
    investment_summary["ebit"]
    / investment_summary["capex"]
)

investment_summary["simple_payback"] = (
    investment_summary["capex"]
    / investment_summary["ebitda"].where(
        investment_summary["ebitda"] > 0
    )
)

print(
    investment_summary.groupby("station_type")[
        [
            "revenue",
            "ebitda",
            "ebit",
            "capex",
            "annual_rent",
            "ebitda_margin",
            "ebitda_to_capex",
            "ebit_to_capex",
            "simple_payback"
        ]
    ].mean().round(2)
)
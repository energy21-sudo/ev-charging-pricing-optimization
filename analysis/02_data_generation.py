# -*- coding: utf-8 -*-

# %% 1. Imports and configuration

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# Reproducible random numbers
rng = np.random.default_rng(42)

# Project directory
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Simulation period
start_date = "2025-01-01"
end_date = "2026-01-01"

timestamps = pd.date_range(
    start=start_date,
    end=end_date,
    freq="h",
    inclusive="left"
)

print(f"Number of hours: {len(timestamps):,}")

# %% 2. Generate charging stations

countries = (
    ["France"] * 20
    + ["Germany"] * 10
    + ["Belgium"] * 8
    + ["Italy"] * 7
    + ["Spain"] * 5
)

station_types = np.array(
    ["Motorway"] * 20
    + ["Urban"] * 20
    + ["Retail"] * 10
)

rng.shuffle(station_types)

stations = pd.DataFrame({
    "station_id": [
        f"ST_{i:03d}" for i in range(1, 51)
    ],
    "country": countries,
    "station_type": station_types,
    "charging_points": 8,
    "charging_power_kw": 150
})

# Characteristics by station type
type_parameters = {
    "Motorway": {
        "base_sessions": 75,
        "base_price": 0.65,
        "kwh_per_session": 45,
        "true_elasticity": -1.8,
        "cross_elasticity": 0.5
    },
    "Urban": {
        "base_sessions": 50,
        "base_price": 0.55,
        "kwh_per_session": 30,
        "true_elasticity": -3.0,
        "cross_elasticity": 1.2
    },
    "Retail": {
        "base_sessions": 55,
        "base_price": 0.50,
        "kwh_per_session": 25,
        "true_elasticity": -2.5,
        "cross_elasticity": 0.9
    }
}

for parameter in type_parameters["Motorway"]:

    mapping = {
        station_type: values[parameter]
        for station_type, values
        in type_parameters.items()
    }

    stations[parameter] = (
        stations["station_type"].map(mapping)
    )

# Some stations are naturally more popular
stations["popularity_factor"] = rng.uniform(
    0.7, 1.3, len(stations)
)

print(stations.head())

# %% 2B. Station-specific cost structure

cost_parameters = {
    "Motorway": {
        "annual_rent": 25000,
        "annual_maintenance": 20000,
        "annual_other_fixed_costs": 20000,
        "grid_cost": 0.08,
        "other_variable_cost": 0.035,
        "equipment_capex": 350000,
        "grid_connection_capex": 200000,
        "civil_works_capex": 150000
    },
    "Urban": {
        "annual_rent": 60000,
        "annual_maintenance": 15000,
        "annual_other_fixed_costs": 25000,
        "grid_cost": 0.06,
        "other_variable_cost": 0.025,
        "equipment_capex": 350000,
        "grid_connection_capex": 100000,
        "civil_works_capex": 100000
    },
    "Retail": {
        "annual_rent": 20000,
        "annual_maintenance": 15000,
        "annual_other_fixed_costs": 15000,
        "grid_cost": 0.05,
        "other_variable_cost": 0.025,
        "equipment_capex": 350000,
        "grid_connection_capex": 75000,
        "civil_works_capex": 75000
    }
}

for parameter in cost_parameters["Motorway"]:

    mapping = {
        station_type: values[parameter]
        for station_type, values
        in cost_parameters.items()
    }

    stations[parameter] = (
        stations["station_type"].map(mapping)
    )

stations["annual_fixed_cost"] = (
    stations["annual_rent"]
    + stations["annual_maintenance"]
    + stations["annual_other_fixed_costs"]
)

stations["total_capex"] = (
    stations["equipment_capex"]
    + stations["grid_connection_capex"]
    + stations["civil_works_capex"]
)

stations["asset_lifetime"] = 15

stations["annual_depreciation"] = (
    stations["total_capex"]
    / stations["asset_lifetime"]
)


# %% 3. Generate hourly panel dataset

hours = pd.DataFrame({
    "timestamp": timestamps
})

df = stations.merge(hours, how="cross")

df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["month"] = df["timestamp"].dt.month

df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

print(f"Dataset shape: {df.shape}")
print(df.head())


# %% 4. Hourly demand profiles

h = df["hour"]

motorway_profile = (
    0.2 + 1.8 * np.exp(-((h - 12) / 4)**2)
)

urban_profile = (
    0.2
    + 1.6 * np.exp(-((h - 8) / 2.5)**2)
    + 1.9 * np.exp(-((h - 18) / 3)**2)
)

retail_profile = (
    0.15 + 1.8 * np.exp(-((h - 14) / 5)**2)
)

df["hourly_factor"] = np.select(
    [
        df["station_type"] == "Motorway",
        df["station_type"] == "Urban",
        df["station_type"] == "Retail"
    ],
    [
        motorway_profile,
        urban_profile,
        retail_profile
    ],
    default=1.0
)

# Normalize profiles to an average of 1
df["hourly_factor"] /= (
    df.groupby("station_type")["hourly_factor"]
    .transform("mean")
)


# %% 5. Weekly and seasonal demand

df["weekend_factor"] = np.select(
    [
        (df["station_type"] == "Motorway")
        & (df["is_weekend"] == 1),

        (df["station_type"] == "Urban")
        & (df["is_weekend"] == 1),

        (df["station_type"] == "Retail")
        & (df["is_weekend"] == 1)
    ],
    [1.25, 0.85, 1.30],
    default=1.0
)

# Summer travel peak
df["seasonal_factor"] = (
    1 + 0.15 * np.cos(
        2 * np.pi * (df["month"] - 7) / 12
    )
)


# %% 6. Electricity procurement costs

country_costs = {
    "France": 0.17,
    "Germany": 0.21,
    "Belgium": 0.19,
    "Italy": 0.23,
    "Spain": 0.16
}

# One electricity market observation
# per country and hour

market = df[
    ["country", "timestamp", "hour"]
].drop_duplicates().copy()

market["base_electricity_cost"] = (
    market["country"].map(country_costs)
)

solar_effect = (
    -0.09 * np.exp(
        -((market["hour"] - 13) / 3)**2
    )
)

evening_peak = (
    0.10 * np.exp(
        -((market["hour"] - 19) / 2.5)**2
    )
)

market["electricity_cost"] = (
    market["base_electricity_cost"]
    + solar_effect
    + evening_peak
    + rng.normal(0, 0.025, len(market))
).clip(lower=0.02)

df = df.merge(
    market[
        ["country", "timestamp", "electricity_cost"]
    ],
    on=["country", "timestamp"],
    how="left",
    validate="many_to_one"
)



df["variable_cost"] = (
    df["electricity_cost"]
    + df["grid_cost"]
    + df["other_variable_cost"]
)


# %% 7. Generate charging prices

# Prices change at station-day level
df["date"] = df["timestamp"].dt.normalize()

daily_prices = df[
    ["station_id", "date", "base_price"]
].drop_duplicates().copy()

daily_prices["price_per_kwh"] = (
    daily_prices["base_price"]
    + rng.normal(0, 0.045, len(daily_prices))
).clip(0.35, 0.85).round(2)

daily_prices["competitor_price"] = (
    daily_prices["base_price"]
    + rng.normal(0, 0.05, len(daily_prices))
).clip(0.35, 0.85).round(2)

df = df.merge(
    daily_prices[
        [
            "station_id",
            "date",
            "price_per_kwh",
            "competitor_price"
        ]
    ],
    on=["station_id", "date"],
    how="left",
    validate="many_to_one"
)


# %% 8. Expected charging demand

df["baseline_hourly_demand"] = (
    df["base_sessions"] / 24
    * df["popularity_factor"]
    * df["hourly_factor"]
    * df["weekend_factor"]
    * df["seasonal_factor"]
)

df["own_price_effect"] = (
    df["price_per_kwh"] / df["base_price"]
) ** df["true_elasticity"]

df["competitor_price_effect"] = (
    df["competitor_price"] / df["base_price"]
) ** df["cross_elasticity"]

df["expected_sessions"] = (
    df["baseline_hourly_demand"]
    * df["own_price_effect"]
    * df["competitor_price_effect"]
)


# %% 9. Simulate observed sessions

df["sessions"] = rng.poisson(
    df["expected_sessions"]
)

# Average energy per session varies
df["average_session_kwh"] = (
    df["kwh_per_session"]
    * rng.lognormal(
        mean=-0.5 * 0.15**2,
        sigma=0.15,
        size=len(df)
    )
)

df["kwh_sold"] = (
    df["sessions"]
    * df["average_session_kwh"]
)


# %% 10. Financial performance

df["revenue"] = (
    df["kwh_sold"]
    * df["price_per_kwh"]
)

df["variable_cost_total"] = (
    df["kwh_sold"]
    * df["variable_cost"]
)

df["contribution_margin"] = (
    df["revenue"]
    - df["variable_cost_total"]
)

# Allocate annual fixed costs across hours
df["fixed_cost"] = (
    df["annual_fixed_cost"] / len(timestamps)
)

df["ebitda"] = (
    df["contribution_margin"]
    - df["fixed_cost"]
)

df["depreciation"] = (
    df["annual_depreciation"] / len(timestamps)
)

df["ebit"] = (
    df["ebitda"] - df["depreciation"]
)

df["energy_utilization"] = (
    df["kwh_sold"]
    / (
        df["charging_points"]
        * df["charging_power_kw"]
    )
)


# %% 11. Network performance

print("\nNETWORK PERFORMANCE")
print("-" * 40)

print(f"Stations: {df['station_id'].nunique()}")
print(f"Observations: {len(df):,}")
print(f"Sessions: {df['sessions'].sum():,}")

print(
    f"Electricity sold: "
    f"{df['kwh_sold'].sum() / 1e6:.2f} GWh"
)

print(f"Revenue: €{df['revenue'].sum():,.0f}")

print(
    f"Contribution margin: "
    f"€{df['contribution_margin'].sum():,.0f}"
)

print(f"EBITDA: €{df['ebitda'].sum():,.0f}")

print(
    f"EBITDA margin: "
    f"{df['ebitda'].sum() / df['revenue'].sum():.1%}"
)

print(
    f"Average energy utilization: "
    f"{df['energy_utilization'].mean():.1%}"
)

print("\nPERFORMANCE BY STATION TYPE")

summary = df.groupby("station_type").agg(
    stations=("station_id", "nunique"),
    sessions=("sessions", "sum"),
    electricity_sold=("kwh_sold", "sum"),
    revenue=("revenue", "sum"),
    ebitda=("ebitda", "sum")
)

summary["ebitda_margin"] = (
    summary["ebitda"] / summary["revenue"]
)

summary["ebitda_per_station"] = (
    summary["ebitda"] / summary["stations"]
)

print(summary.round(2))


# %% 12. Visualize hourly demand

hourly_demand = df.groupby(
    ["hour", "station_type"]
)["sessions"].mean().unstack()

hourly_demand.plot(figsize=(10, 6))

plt.xlabel("Hour of day")
plt.ylabel("Average charging sessions per station")
plt.title("Hourly charging demand by station type")

plt.xticks(range(0, 24, 2))
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()


# %% 13. Data quality checks

assert len(df) == 438000

assert df["station_id"].nunique() == 50

assert not df.duplicated(
    ["station_id", "timestamp"]
).any()

assert df["sessions"].ge(0).all()

assert df["price_per_kwh"].between(
    0.35, 0.85
).all()

assert not df.isna().any().any()

assert np.allclose(
    df["revenue"],
    df["variable_cost_total"]
    + df["contribution_margin"]
)

print("All data quality checks passed.")

# Flag capacity violations for future modelling
capacity_violations = (
    df["energy_utilization"] > 1
).sum()

print(
    f"Hours exceeding theoretical capacity: "
    f"{capacity_violations}"
)


# %% 14. Export datasets

# Save the true simulation parameters
stations.to_csv(
    DATA_DIR / "simulation_parameters.csv",
    index=False
)

# Keep only observable business variables
observable_columns = [
    "station_id",
    "country",
    "station_type",
    "timestamp",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "charging_points",
    "charging_power_kw",
    "price_per_kwh",
    "competitor_price",
    "electricity_cost",
    "grid_cost",
    "other_variable_cost",
    "variable_cost",
    "sessions",
    "kwh_sold",
    "revenue",
    "variable_cost_total",
    "contribution_margin",
    "fixed_cost",
    "ebitda",
    "energy_utilization"
]

observable_columns += [
    "annual_rent",
    "annual_maintenance",
    "annual_other_fixed_costs",
    "annual_fixed_cost",
    "total_capex",
    "asset_lifetime",
    "depreciation",
    "ebit"
]

observed_data = df[observable_columns]

observed_data.to_csv(
    DATA_DIR / "charging_network.csv",
    index=False
)

print(f"Dataset saved to: {DATA_DIR}")
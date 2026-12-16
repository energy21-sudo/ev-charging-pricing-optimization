# %% 1. Import libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# %% 2. Business assumptions

# Infrastructure
charging_points = 8
charging_power_kw = 150

# Demand
sessions_per_day = 60
kwh_per_session = 35
average_session_minutes = 25

# Pricing (excluding VAT)
price_per_kwh = 0.59

# Variable costs per kWh delivered
electricity_cost = 0.20
grid_cost = 0.07
other_variable_cost = 0.03

# Annual fixed operating costs
rent = 25000
maintenance = 15000
other_fixed_costs = 20000

# Investment
capex = 600000
asset_lifetime = 15

days_per_year = 365

# %% 3. Station economics

annual_sessions = sessions_per_day * days_per_year
annual_kwh = annual_sessions * kwh_per_session

variable_cost_per_kwh = (
    electricity_cost
    + grid_cost
    + other_variable_cost
)

revenue = annual_kwh * price_per_kwh

variable_costs = annual_kwh * variable_cost_per_kwh

contribution_margin = revenue - variable_costs

fixed_costs = rent + maintenance + other_fixed_costs

ebitda = contribution_margin - fixed_costs

depreciation = capex / asset_lifetime

ebit = ebitda - depreciation

simple_payback = capex / ebitda

utilization = (
    sessions_per_day * average_session_minutes
    / (charging_points * 24 * 60)
)

print(f"Annual sessions: {annual_sessions:,}")
print(f"Annual electricity sold: {annual_kwh:,.0f} kWh")
print(f"Revenue: €{revenue:,.0f}")
print(f"Variable costs: €{variable_costs:,.0f}")
print(f"Contribution margin: €{contribution_margin:,.0f}")
print(f"Fixed costs: €{fixed_costs:,.0f}")
print(f"EBITDA: €{ebitda:,.0f}")
print(f"EBIT: €{ebit:,.0f}")
print(f"Simple payback: {simple_payback:.1f} years")
print(f"Utilization: {utilization:.1%}")




# %% 4. Break-even analysis

unit_contribution = price_per_kwh - variable_cost_per_kwh

breakeven_kwh = fixed_costs / unit_contribution

breakeven_sessions = (
    breakeven_kwh / kwh_per_session / days_per_year
)

accounting_breakeven_sessions = (
    (fixed_costs + depreciation)
    / unit_contribution
    / kwh_per_session
    / days_per_year
)

print(f"EBITDA break-even: {breakeven_sessions:.1f} sessions/day")

print(
    f"EBIT break-even: "
    f"{accounting_breakeven_sessions:.1f} sessions/day"
)



# %% 5. Pricing sensitivity analysis

prices = np.arange(0.35, 0.86, 0.05)
demand_levels = np.arange(20, 101, 10)

results = pd.DataFrame(
    index=demand_levels,
    columns=np.round(prices, 2),
    dtype=float
)

for demand in demand_levels:
    for price in prices:

        volume = demand * kwh_per_session * days_per_year

        profit = (
            volume * (price - variable_cost_per_kwh)
            - fixed_costs
        )

        results.loc[demand, round(price, 2)] = profit

print(results.round(0))



# %% 6. Visualize pricing sensitivity

fig, ax = plt.subplots(figsize=(12, 6))

im = ax.imshow(
    results.values,
    cmap="RdYlGn",
    aspect="auto",
    origin="lower"
)

ax.set_xticks(range(len(results.columns)))
ax.set_xticklabels(
    [f"€{p:.2f}" for p in results.columns]
)

ax.set_yticks(range(len(results.index)))
ax.set_yticklabels(results.index)

ax.set_xlabel("Charging price (€/kWh)")
ax.set_ylabel("Daily charging sessions")
ax.set_title("Annual EBITDA sensitivity")

fig.colorbar(im, ax=ax, label="Annual EBITDA (€)")

plt.tight_layout()
plt.show()




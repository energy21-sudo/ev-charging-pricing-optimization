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


# %% 7. Evaluate a proposed price reduction

new_price = 0.49

# Demand required to maintain revenue
revenue_neutral_sessions = (
    sessions_per_day * price_per_kwh / new_price
)

# Demand required to maintain EBITDA
profit_neutral_sessions = (
    sessions_per_day
    * (price_per_kwh - variable_cost_per_kwh)
    / (new_price - variable_cost_per_kwh)
)

required_demand_growth = (
    profit_neutral_sessions / sessions_per_day - 1
)

print(f"Original price: €{price_per_kwh:.2f}")
print(f"New price: €{new_price:.2f}")

print(
    f"Revenue-neutral demand: "
    f"{revenue_neutral_sessions:.1f} sessions/day"
)

print(
    f"Profit-neutral demand: "
    f"{profit_neutral_sessions:.1f} sessions/day"
)

print(f"Required demand growth: {required_demand_growth:.1%}")

# %% 8. Constant elasticity demand model

elasticity = -1.5

def predict_demand(price, elasticity):
    return sessions_per_day * (
        price / price_per_kwh
    ) ** elasticity


def calculate_ebitda(price, elasticity):

    demand = predict_demand(price, elasticity)

    annual_volume = (
        demand * kwh_per_session * days_per_year
    )

    return (
        annual_volume
        * (price - variable_cost_per_kwh)
        - fixed_costs
    )


predicted_demand = predict_demand(new_price, elasticity)
predicted_ebitda = calculate_ebitda(new_price, elasticity)

print(f"Assumed elasticity: {elasticity}")
print(f"Predicted demand: {predicted_demand:.1f} sessions/day")
print(f"Predicted EBITDA: €{predicted_ebitda:,.0f}")

# %% 9. Find the optimal charging price

price_range = np.linspace(0.35, 0.85, 501)

elasticities = [-0.5, -1.0, -1.5, -2.0, -3.0]

fig, ax = plt.subplots(figsize=(10, 6))

for e in elasticities:

    profits = calculate_ebitda(price_range, e)

    optimal_index = np.argmax(profits)
    optimal_price = price_range[optimal_index]

    ax.plot(
        price_range,
        profits,
        label=f"Elasticity = {e}"
    )

    ax.scatter(optimal_price, profits[optimal_index])

    print(
        f"Elasticity: {e:4.1f} | "
        f"Optimal price: €{optimal_price:.3f} | "
        f"EBITDA: €{profits[optimal_index]:,.0f}"
    )

ax.axvline(
    price_per_kwh,
    linestyle="--",
    color="grey",
    label="Current price"
)

ax.set_xlabel("Charging price (€/kWh)")
ax.set_ylabel("Annual EBITDA (€)")
ax.set_title("Optimal charging price under different elasticities")
ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()

# %% 10. Analytical optimal pricing

def analytical_optimal_price(cost, elasticity):
    """
    Calculate the unconstrained optimal price
    under constant-elasticity demand.
    """

    if elasticity >= -1:
        return np.inf

    return cost * elasticity / (1 + elasticity)


elasticities = [-0.5, -1, -1.5, -2, -2.5, -3, -4, -5]

for e in elasticities:

    theoretical_price = analytical_optimal_price(
        variable_cost_per_kwh, e
    )

    constrained_price = np.clip(
        theoretical_price, 0.35, 0.85
    )

    print(
        f"Elasticity: {e:5.1f} | "
        f"Theoretical price: {theoretical_price:.3f} | "
        f"Constrained price: {constrained_price:.3f}"
    )

# %% 11. Cost pass-through analysis

cost_range = np.linspace(0.15, 0.50, 100)

elasticities = [-1.5, -2, -2.5, -3, -4]

fig, ax = plt.subplots(figsize=(10, 6))

for e in elasticities:

    optimal_prices = analytical_optimal_price(
        cost_range, e
    )

    ax.plot(
        cost_range,
        optimal_prices,
        label=f"Elasticity = {e}"
    )

ax.axhline(
    0.85,
    linestyle="--",
    color="grey",
    label="Maximum permitted price"
)

ax.set_xlabel("Variable cost (€/kWh)")
ax.set_ylabel("Theoretical optimal price (€/kWh)")
ax.set_title("Cost pass-through and price elasticity")

ax.legend()
ax.grid(alpha=0.2)

plt.tight_layout()
plt.show()
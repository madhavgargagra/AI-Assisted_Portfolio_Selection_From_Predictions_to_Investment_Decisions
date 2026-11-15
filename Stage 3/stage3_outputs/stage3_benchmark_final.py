
"""Stage 3: Traditional Portfolio Benchmarks
Strategies:
1. Equal Weight
2. Historical Mean-Variance Optimization (MVO)
3. Minimum-Variance Portfolio
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

N_WEEKS = 52
CAP = 0.30
RF_ANNUAL = 0.0


def optimize_mvo(returns, rf_annual=RF_ANNUAL):
    """Maximize historical Sharpe ratio with long-only, capped weights."""
    mu = returns.mean().to_numpy() * 52
    cov = returns.cov().to_numpy() * 52
    n = len(mu)

    def neg_sharpe(w):
        risk = np.sqrt(max(float(w @ cov @ w), 1e-16))
        return -(float(w @ mu) - rf_annual) / risk

    starts = [np.ones(n) / n]
    starts += [
        np.where(np.arange(n) == j, CAP, (1 - CAP) / (n - 1))
        for j in range(n)
    ]

    candidates = []

    for start in starts:
        sol = minimize(
            neg_sharpe,
            start,
            method="SLSQP",
            bounds=[(0, CAP)] * n,
            constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1}],
            options={"maxiter": 2000, "ftol": 1e-9}
        )

        w = sol.x

        if (
            sol.success
            and np.all(np.isfinite(w))
            and abs(w.sum() - 1) < 1e-5
            and w.min() >= -1e-6
            and w.max() <= CAP + 1e-6
        ):
            candidates.append(w)

    if not candidates:
        raise RuntimeError("No feasible MVO solution found.")

    return min(candidates, key=neg_sharpe)


def optimize_min_variance(returns):
    """Minimize portfolio variance with long-only, capped weights."""
    cov = returns.cov().to_numpy() * 52
    n = len(cov)

    def portfolio_variance(w):
        return float(w @ cov @ w)

    initial_weights = np.ones(n) / n

    result = minimize(
        portfolio_variance,
        initial_weights,
        method="SLSQP",
        bounds=[(0, CAP)] * n,
        constraints=[
            {"type": "eq", "fun": lambda w: np.sum(w) - 1}
        ],
        options={"maxiter": 2000, "ftol": 1e-12}
    )

    w = result.x

    if (
        not result.success
        or not np.all(np.isfinite(w))
        or abs(w.sum() - 1) > 1e-5
        or w.min() < -1e-6
        or w.max() > CAP + 1e-6
    ):
        raise RuntimeError(
            "Minimum-Variance optimization failed: " + result.message
        )

    return w


def calculate_metrics(weights, returns):
    """Calculate annualized historical return, volatility and Sharpe ratio."""
    mu = returns.mean().to_numpy() * 52
    cov = returns.cov().to_numpy() * 52

    annual_return = float(weights @ mu)
    annual_volatility = float(
        np.sqrt(max(weights @ cov @ weights, 0))
    )

    sharpe = (
        (annual_return - RF_ANNUAL) / annual_volatility
        if annual_volatility > 0
        else np.nan
    )

    return annual_return, annual_volatility, sharpe


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="train_data.csv"
    )

    parser.add_argument(
        "--output",
        default="results_final"
    )

    args = parser.parse_args()

    output_folder = Path(args.output)
    output_folder.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input, parse_dates=["date"])

    required = {"date", "symbol", "ret_1w"}

    if not required.issubset(df.columns):
        raise ValueError(
            "Missing columns: " + str(required - set(df.columns))
        )

    if df.duplicated(["date", "symbol"]).any():
        raise ValueError("Duplicate stock-date rows found.")

    returns = (
        df.pivot(
            index="date",
            columns="symbol",
            values="ret_1w"
        )
        .sort_index()
    )

    if returns.isna().any().any():
        raise ValueError("Missing return values found.")

    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Non-finite return values found.")

    if returns.shape[1] != 10 or len(returns) < N_WEEKS:
        raise ValueError(
            "Expected 10 stocks and at least 52 weekly observations."
        )

    equal_weights = np.ones(returns.shape[1]) / returns.shape[1]

    all_weights = []
    all_metrics = []

    # Start after the first 52 weeks so each strategy
    # has one complete year of historical data.
    for k in range(N_WEEKS, len(returns) + 1):

        window = returns.iloc[k - N_WEEKS:k]
        decision_date = window.index[-1]

        strategies = [
            ("Equal Weight", equal_weights),
            ("Historical MVO", optimize_mvo(window)),
            ("Minimum Variance", optimize_min_variance(window))
        ]

        for strategy_name, weights in strategies:

            annual_return, annual_volatility, sharpe = (
                calculate_metrics(weights, window)
            )

            for symbol, weight in zip(returns.columns, weights):
                all_weights.append({
                    "decision_date": decision_date,
                    "strategy": strategy_name,
                    "symbol": symbol,
                    "weight": float(weight)
                })

            all_metrics.append({
                "decision_date": decision_date,
                "strategy": strategy_name,
                "estimated_annual_return": annual_return,
                "estimated_annual_volatility": annual_volatility,
                "estimated_sharpe": sharpe
            })

    weights_df = pd.DataFrame(all_weights)
    metrics_df = pd.DataFrame(all_metrics)

    # Save rolling results
    weights_df.to_csv(
        output_folder / "rolling_portfolio_weights.csv",
        index=False
    )

    metrics_df.to_csv(
        output_folder / "rolling_portfolio_estimates.csv",
        index=False
    )

    # Save the latest portfolio weights
    latest_date = weights_df["decision_date"].max()

    latest_weights = (
        weights_df[weights_df["decision_date"] == latest_date]
        .pivot(
            index="symbol",
            columns="strategy",
            values="weight"
        )
    )

    latest_weights.to_csv(
        output_folder / "latest_training_weights.csv"
    )

    # Save the latest metrics
    latest_metrics = metrics_df[
        metrics_df["decision_date"] == latest_date
    ]

    latest_metrics.to_csv(
        output_folder / "latest_training_metrics.csv",
        index=False
    )

    # Create portfolio weight chart
    ax = latest_weights.plot(
        kind="bar",
        figsize=(12, 6),
        rot=45
    )

    ax.set_ylabel("Portfolio Weight")
    ax.set_xlabel("Stock")
    ax.set_title(
        f"Traditional Portfolio Weights ({latest_date.date()})"
    )

    plt.tight_layout()

    plt.savefig(
        output_folder / "portfolio_weights.png",
        dpi=180
    )

    plt.close()

    print("\nStage 3 results generated successfully!")
    print("Output folder:", output_folder.resolve())

    print("\nLATEST PORTFOLIO WEIGHTS:")
    print(latest_weights.round(4).to_string())

    print("\nLATEST PORTFOLIO METRICS:")
    print(latest_metrics.to_string(index=False))

    print("\nWEIGHT TOTALS:")
    print(latest_weights.sum().round(6))

    print(
        "\nNOTE: Metrics are historical in-sample estimates, "
        "not out-of-sample performance."
    )


if __name__ == "__main__":
    main()

"""
Personal Spending Analysis
Explores a simulated year of expense transactions using the core Python data stack.

NumPy      -> generate the simulated transactions
Pandas     -> clean, group and summarise the data
SciPy      -> trend line and significance test
Matplotlib -> layout and trend chart
Seaborn    -> category and heatmap charts
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

SEED = 42
N_TRANSACTIONS = 1200
CATEGORIES = ["Food", "Transport", "Rent", "Shopping", "Bills", "Entertainment"]
MEAN_SPEND = np.array([250, 120, 1500, 400, 300, 200])  # typical amount per category


def generate_data(n=N_TRANSACTIONS, seed=SEED):
    """Create a simulated year of transactions with NumPy."""
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    cat_idx = rng.choice(len(CATEGORIES), size=n, p=[0.30, 0.20, 0.05, 0.15, 0.15, 0.15])
    amounts = rng.lognormal(mean=np.log(MEAN_SPEND[cat_idx]), sigma=0.35)
    # Mild upward drift through the year so there is a real trend to find
    amounts = amounts * (1 + 0.15 * dates.dayofyear.to_numpy() / 365)
    df = pd.DataFrame({"date": dates, "category": np.array(CATEGORIES)[cat_idx],
                       "amount": amounts.round(2)})
    return df.sort_values("date").reset_index(drop=True)


def prepare(df):
    """Clean and add helper columns with Pandas."""
    df = df.dropna().drop_duplicates().copy()
    df["month"] = df["date"].dt.month
    df["is_weekend"] = df["date"].dt.dayofweek >= 5
    return df


def analyse(df):
    """Run the statistics with SciPy."""
    monthly = df.groupby("month")["amount"].sum()
    trend = stats.linregress(monthly.index, monthly.values)
    weekend = df.loc[df["is_weekend"], "amount"]
    weekday = df.loc[~df["is_weekend"], "amount"]
    ttest = stats.ttest_ind(weekend, weekday, equal_var=False)
    df["zscore"] = stats.zscore(df["amount"])
    outliers = df[df["zscore"].abs() > 3]
    return monthly, trend, ttest, outliers


def plot(df, monthly, trend, path="spending_report.png"):
    """Build a 2x2 dashboard with Matplotlib and Seaborn."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].plot(monthly.index, monthly.values, marker="o", label="Monthly total")
    axes[0, 0].plot(monthly.index, trend.intercept + trend.slope * monthly.index,
                    "--", label=f"Trend (slope {trend.slope:,.0f}/month)")
    axes[0, 0].set(title="Monthly spending trend", xlabel="Month", ylabel="Amount")
    axes[0, 0].legend()

    order = df.groupby("category")["amount"].sum().sort_values(ascending=False).index
    sns.barplot(data=df, x="category", y="amount", estimator=np.sum, errorbar=None,
                order=order, ax=axes[0, 1])
    axes[0, 1].set(title="Total spend by category", xlabel="", ylabel="Amount")
    axes[0, 1].tick_params(axis="x", rotation=30)

    sns.boxplot(data=df, x="category", y="amount", order=order, ax=axes[1, 0])
    axes[1, 0].set(title="Spread of amounts per category", xlabel="", ylabel="Amount")
    axes[1, 0].tick_params(axis="x", rotation=30)

    pivot = df.pivot_table(index="category", columns="month", values="amount", aggfunc="sum")
    sns.heatmap(pivot, cmap="YlGnBu", ax=axes[1, 1], cbar_kws={"label": "Amount"})
    axes[1, 1].set(title="Category by month", xlabel="Month", ylabel="")

    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    df = prepare(generate_data())
    monthly, trend, ttest, outliers = analyse(df)
    plot(df, monthly, trend)

    print(f"Transactions analysed: {len(df)}")
    print(f"Total spend: {df['amount'].sum():,.2f}")
    print("\nTop categories:\n", df.groupby("category")["amount"].sum().nlargest(3).round(2))
    print(f"\nTrend: spending changes by {trend.slope:,.2f} per month (r = {trend.rvalue:.2f}, p = {trend.pvalue:.4f})")
    print(f"Weekend vs weekday amounts: t = {ttest.statistic:.2f}, p = {ttest.pvalue:.4f}")
    print(f"Outlier transactions (|z| > 3): {len(outliers)}")
    print("\nChart saved to spending_report.png")


if __name__ == "__main__":
    main()

"""Load M5 sales, pick the item sample, and compute training demand statistics."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

STORES = ["CA_1", "CA_2", "CA_3", "CA_4"]
TEST_DAYS = 182
RECENT_DAYS = 365
N_PER_BUCKET = 10
SEED = 7


def load_calendar():
    cal = pd.read_csv(RAW / "calendar.csv", usecols=["date", "d", "wm_yr_wk"])
    cal["date"] = pd.to_datetime(cal["date"])
    return cal


def load_sales_wide():
    sales = pd.read_csv(RAW / "sales_train_evaluation.csv")
    return sales[sales["store_id"].isin(STORES)].reset_index(drop=True)


def day_columns(sales):
    cols = [c for c in sales.columns if c.startswith("d_")]
    return sorted(cols, key=lambda c: int(c.split("_")[1]))


def split_days(day_cols):
    return day_cols[:-TEST_DAYS], day_cols[-TEST_DAYS:]


def pick_items(sales, day_cols, seed=SEED):
    """Rank items by mean daily sales across the 4 stores, then take 10 from each third.

    Ranking and bucketing happen on the training window only, so the test
    window never influences which items are studied.
    """
    train_days, _ = split_days(day_cols)
    # Last year of TRAINING, not of the series. Cutting dead items on a window
    # that reaches into the test period would be selecting on the answer.
    recent_days = train_days[-RECENT_DAYS:]

    totals = sales.groupby("item_id", observed=True)[train_days].sum()
    mean_daily = totals.sum(axis=1) / len(train_days)

    recent = sales.groupby("item_id", observed=True)[recent_days].sum().sum(axis=1)
    alive = recent[recent > 0].index
    mean_daily = mean_daily.loc[mean_daily.index.isin(alive)].sort_values()

    # qcut on rank rather than value: many slow items share a mean, and cutting
    # on value puts them all in one bucket and leaves another empty.
    buckets = pd.qcut(mean_daily.rank(method="first"), 3,
                      labels=["slow", "medium", "fast"])

    rng = np.random.default_rng(seed)
    picked = []
    for name in ["fast", "medium", "slow"]:
        members = mean_daily.index[buckets == name]
        take = rng.choice(members, size=N_PER_BUCKET, replace=False)
        picked.extend((item, name) for item in take)

    out = pd.DataFrame(picked, columns=["item_id", "speed"])
    out["mean_daily_all_stores"] = out["item_id"].map(mean_daily).round(4)
    return out.sort_values(["speed", "item_id"]).reset_index(drop=True)


def to_long(sales, items, day_cols, cal):
    """Melt only the selected items, which keeps this to a few hundred thousand rows."""
    sel = sales[sales["item_id"].isin(items["item_id"])]
    long = sel.melt(
        id_vars=["item_id", "store_id"],
        value_vars=day_cols,
        var_name="d",
        value_name="units",
    )
    long = long.merge(cal[["d", "date", "wm_yr_wk"]], on="d", how="left")
    long["units"] = long["units"].astype("int32")
    return long.sort_values(["item_id", "store_id", "date"]).reset_index(drop=True)


def demand_stats(train_long):
    """Mean, sd and zero-share per item and store."""
    g = train_long.groupby(["item_id", "store_id"], observed=True)["units"]
    stats = g.agg(mean_d="mean", sd_d="std", days="size").reset_index()
    zero = g.apply(lambda s: (s == 0).mean()).reset_index(name="zero_share")
    stats = stats.merge(zero, on=["item_id", "store_id"])
    return stats.round(4)


def dc_demand(train_long):
    """Aggregate demand per item across the 4 stores, by date.

    sd here is the real aggregate standard deviation, not the square root of
    summed store variances. Policy B depends on the difference.
    """
    daily = (train_long.groupby(["item_id", "date"], observed=True)["units"]
             .sum().reset_index())
    g = daily.groupby("item_id", observed=True)["units"]
    return g.agg(mean_d="mean", sd_d="std").reset_index().round(4)


def store_correlation(train_long):
    """Mean pairwise correlation of daily demand across the 4 stores, per item."""
    rows = []
    for item, part in train_long.groupby("item_id", observed=True):
        wide = part.pivot_table(index="date", columns="store_id", values="units")
        c = wide.corr()
        off = c.where(~np.eye(len(c), dtype=bool))
        rows.append({
            "item_id": item,
            "mean_pairwise_corr": off.stack().mean(),
            "min_pairwise_corr": off.stack().min(),
            "max_pairwise_corr": off.stack().max(),
        })
    return pd.DataFrame(rows).round(4)


def avg_prices(items):
    """Average sell price per item and store over the whole price history."""
    prices = pd.read_csv(RAW / "sell_prices.csv")
    prices = prices[prices["store_id"].isin(STORES)
                    & prices["item_id"].isin(items["item_id"])]
    out = (prices.groupby(["item_id", "store_id"], observed=True)["sell_price"]
           .mean().reset_index(name="avg_price"))
    return out.round(4)


def build():
    RESULTS.mkdir(parents=True, exist_ok=True)
    cal = load_calendar()
    sales = load_sales_wide()
    day_cols = day_columns(sales)
    train_days, test_days = split_days(day_cols)

    items = pick_items(sales, day_cols)
    long = to_long(sales, items, day_cols, cal)
    long = long.merge(items[["item_id", "speed"]], on="item_id", how="left")

    train_long = long[long["d"].isin(train_days)]
    test_long = long[long["d"].isin(test_days)]

    stats = demand_stats(train_long).merge(items[["item_id", "speed"]], on="item_id")
    dc = dc_demand(train_long)
    corr = store_correlation(train_long)
    prices = avg_prices(items)

    items.to_csv(RESULTS / "items.csv", index=False)
    stats.to_csv(RESULTS / "demand_stats.csv", index=False)
    dc.to_csv(RESULTS / "dc_demand.csv", index=False)
    corr.to_csv(RESULTS / "store_correlation.csv", index=False)
    prices.to_csv(RESULTS / "prices.csv", index=False)

    return {
        "items": items,
        "long": long,
        "train_long": train_long,
        "test_long": test_long,
        "stats": stats,
        "dc": dc,
        "corr": corr,
        "prices": prices,
        "train_days": train_days,
        "test_days": test_days,
    }


if __name__ == "__main__":
    out = build()
    print(f"items {len(out['items'])}  train days {len(out['train_days'])}  "
          f"test days {len(out['test_days'])}")
    print(f"long rows {len(out['long']):,}")
    print()
    print(out["items"].groupby("speed")["mean_daily_all_stores"]
          .agg(["count", "min", "mean", "max"]).round(3).to_string())
    print()
    print("mean pairwise store correlation by speed:")
    merged = out["corr"].merge(out["items"][["item_id", "speed"]], on="item_id")
    print(merged.groupby("speed")["mean_pairwise_corr"].mean().round(3).to_string())

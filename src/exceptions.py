"""Exception report: where the network stands on the last day of the test."""

from pathlib import Path

import numpy as np
import pandas as pd

import policy
import simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# A planner looks two weeks out, which is roughly one DC replenishment cycle.
HORIZON_DAYS = 14

# Flag at one chance in four rather than one in two: by the time a stockout is
# more likely than not it is too late to do anything about it.
STOCKOUT_PROB = 0.25

# Three months of cover on a grocery item is money sitting still.
EXCESS_DAYS = 90

# Run rate from the last eight weeks of actuals, not the training mean. The
# training mean is what mis-sized half these items in the first place.
RUN_RATE_WINDOW = 56

# Enough replications to separate 0.25 from 0.35; not enough to quote three
# decimal places, and the report does not.
N_SIMS = 300

SEED = 23


def run_rates(test_long, window=RUN_RATE_WINDOW):
    """Mean and sd of recent daily demand, per item and store, and for the DC."""
    recent = test_long[test_long["date"] > test_long["date"].max()
                       - pd.Timedelta(days=window)]
    store = (recent.groupby(["item_id", "store_id"], observed=True)["units"]
             .agg(run_rate="mean", run_sd="std").reset_index())

    agg = (recent.groupby(["item_id", "date"], observed=True)["units"]
           .sum().reset_index())
    dc = (agg.groupby("item_id", observed=True)["units"]
          .agg(run_rate="mean", run_sd="std").reset_index())
    dc["store_id"] = "DC"
    return pd.concat([store, dc], ignore_index=True)


def sample_demand(mean, sd, days, rng):
    """Draw future demand matching the recent mean and spread.

    These series are overdispersed, so Poisson would understate the spread
    badly. Negative binomial matches both moments where it can.
    """
    mean = max(float(mean), 1e-9)
    var = float(sd) ** 2
    if var <= mean:
        return rng.poisson(mean, size=days)
    p = mean / var
    n = mean * mean / (var - mean)
    return rng.negative_binomial(n, p, size=days)


def project(built, pol="A", horizon=HORIZON_DAYS, n_sims=N_SIMS, seed=SEED):
    """Carry each item forward from the end of the test window.

    The policy keeps running, so this answers whether a location stocks out
    despite being replenished, which is the question a static days of supply
    number cannot answer.
    """
    d = built["demand"]
    rates = run_rates(d["test_long"]).set_index(["item_id", "store_id"])
    rng = np.random.default_rng(seed)
    lead_rng = np.random.default_rng(simulate.SEED)
    rows = []

    for item_id in d["items"]["item_id"]:
        dmat = simulate.demand_matrix(d["test_long"], item_id)
        leads = simulate.lead_time_draws(len(dmat), lead_rng)
        s_store, s_dc = simulate._levels(built["stores"], built["dc"], item_id, pol)
        end = simulate.simulate_item(dmat, s_store, s_dc, leads)

        init = {
            "store_oh": end["end_store_oh"],
            "dc_oh": end["end_dc_oh"],
            "store_in": end["end_store_in"],
            "dc_in": end["end_dc_in"],
        }
        params = [rates.loc[(item_id, s)] for s in policy.STORES]
        dc_params = rates.loc[(item_id, "DC")]

        store_out = np.zeros(len(policy.STORES))
        dc_out = 0.0
        for _ in range(n_sims):
            future = np.column_stack([
                sample_demand(p["run_rate"], p["run_sd"], horizon, rng)
                for p in params
            ])
            fleads = simulate.lead_time_draws(horizon, rng)
            r = simulate.simulate_item(future, s_store, s_dc, fleads, init=init)
            # A stockout is demand arriving with nothing on the shelf. Running
            # the shelf down to zero between deliveries is the policy working,
            # not an exception.
            store_out += (r["lost_by_store"] > 0)
            dc_out += float(r["unfilled"] > 0)

        for i, store in enumerate(policy.STORES):
            rows.append({
                "item_id": item_id, "store_id": store,
                "on_hand": end["end_store_oh"][i],
                "on_order": end["end_store_pipeline"][i],
                "p_stockout": store_out[i] / n_sims,
            })
        rows.append({
            "item_id": item_id, "store_id": "DC",
            "on_hand": end["end_dc_oh"], "on_order": end["end_dc_pipeline"],
            "p_stockout": dc_out / n_sims,
        })

    return pd.DataFrame(rows)


def classify(projected, rates, items):
    """Two exception types from the same position.

    A location can be both: enough stock to last months at the current rate,
    and still at risk because what it holds cannot be moved to where the
    demand is.
    """
    df = projected.merge(rates, on=["item_id", "store_id"], how="left")
    df = df.merge(items[["item_id", "speed"]], on="item_id", how="left")
    df["position"] = df["on_hand"] + df["on_order"]
    df["run_sd"] = df["run_sd"].fillna(0.0)

    # No demand in eight weeks is not infinite cover, it is dead stock, and it
    # is reported as its own thing rather than as a very large number.
    df["no_recent_demand"] = (df["run_rate"] <= 0) & (df["position"] > 0)
    df["days_of_supply"] = np.where(
        df["run_rate"] > 0, df["position"] / df["run_rate"], np.nan)

    df["stockout_risk"] = df["p_stockout"] >= STOCKOUT_PROB
    df["excess"] = (df["days_of_supply"] > EXCESS_DAYS) | df["no_recent_demand"]

    conditions = [
        df["stockout_risk"] & df["excess"],
        df["stockout_risk"],
        df["excess"],
    ]
    df["exception"] = np.select(conditions,
                                ["both", "stockout_risk", "excess"], "ok")
    return df


def build(pol="A"):
    RESULTS.mkdir(parents=True, exist_ok=True)
    built = policy.build()
    d = built["demand"]
    projected = project(built, pol)
    df = classify(projected, run_rates(d["test_long"]), d["items"])

    cols = ["item_id", "store_id", "speed", "on_hand", "on_order", "position",
            "run_rate", "run_sd", "p_stockout", "days_of_supply",
            "no_recent_demand", "exception"]
    out = df[cols].copy()
    order = {"stockout_risk": 0, "both": 1, "excess": 2, "ok": 3}
    out = out.assign(_o=out["exception"].map(order)).sort_values(
        ["_o", "p_stockout"], ascending=[True, False]).drop(columns="_o")
    out.round(4).to_csv(RESULTS / "exceptions.csv", index=False)
    return out


if __name__ == "__main__":
    out = build()
    flagged = out[out["exception"] != "ok"]

    print(f"{len(out)} item-location pairs, {len(flagged)} flagged, "
          f"{HORIZON_DAYS} day horizon, {N_SIMS} replications")
    print()
    print(out["exception"].value_counts().to_string())
    print()
    print("by speed:")
    print(pd.crosstab(out["speed"], out["exception"]).to_string())
    print()

    print("worst stockout risks:")
    top = out[out["exception"].isin(["stockout_risk", "both"])].head(10)
    print(top[["item_id", "store_id", "position", "run_rate",
               "p_stockout", "days_of_supply"]].to_string(index=False))
    print()

    exc = out[out["exception"].isin(["excess", "both"])]
    if len(exc):
        dead = int(exc["no_recent_demand"].sum())
        cover = exc["days_of_supply"].dropna()
        print(f"excess: {len(exc)} locations, {dead} with no demand in "
              f"{RUN_RATE_WINDOW} days")
        if len(cover):
            print(f"  the rest carry {cover.min():.0f} to {cover.max():.0f} "
                  f"days of cover")
    print(f"-> {RESULTS / 'exceptions.csv'}")

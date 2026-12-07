"""Network assumptions, safety stock, and the two stocking policies."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

import demand

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# One CA warehouse serves the four CA stores; the supplier serves the warehouse.
# M5 gives no real network, so this is the smallest structure that still has
# two echelons to make decisions about.
STORES = demand.STORES

# Store replenishment from the DC is a short regional truck run, same every day.
STORE_LEAD_TIME = 2

# Supplier to DC is the long, unreliable leg. Mean 10 days with sd 3 is a
# plausible import lane and it is the only place lead time risk enters.
DC_LEAD_MEAN = 10
DC_LEAD_SD = 3
DC_LEAD_MIN = 3

# Stock is reviewed every day, so an order can be placed every day.
REVIEW_PERIOD = 1

# 95% cycle service: the target used in the base case. Stage 5 sweeps it.
SERVICE_LEVEL = 0.95

# 25% a year of the item's own sell price, the usual retail figure covering
# capital, space and shrink. Converted to a daily rate for the simulation.
HOLDING_RATE = 0.25
DAYS_PER_YEAR = 365

SEED = 7


def z_for(service_level):
    return float(norm.ppf(service_level))


def safety_stock(z, lead_mean, lead_sd, demand_mean, demand_sd):
    """z * sqrt(L * sd_d^2 + mean_d^2 * sd_L^2).

    The second term is what makes the DC expensive: with a mean demand of 20 a
    day and a lead time sd of 3, demand variability stops mattering much.
    """
    var = lead_mean * demand_sd ** 2 + (demand_mean ** 2) * (lead_sd ** 2)
    return z * np.sqrt(var)


def store_levels(stats, z):
    """Per store: safety stock, reorder point, order-up-to level.

    Store lead time is fixed, so sd_L is zero and the second variance term
    drops out entirely.
    """
    out = stats[["item_id", "store_id", "speed", "mean_d", "sd_d"]].copy()
    out["ss"] = safety_stock(z, STORE_LEAD_TIME, 0.0, out["mean_d"], out["sd_d"])
    out["rop"] = STORE_LEAD_TIME * out["mean_d"] + out["ss"]
    out["order_up_to"] = (STORE_LEAD_TIME + REVIEW_PERIOD) * out["mean_d"] + out["ss"]
    return out


def dc_levels(dc, z, lead_mean=DC_LEAD_MEAN, lead_sd=DC_LEAD_SD):
    """The DC's own protection against supplier lead time, on pooled demand.

    This piece is identical under both policies. What the policies disagree
    about is where the store-level protection sits.
    """
    out = dc[["item_id", "mean_d", "sd_d"]].copy()
    out["ss"] = safety_stock(z, lead_mean, lead_sd, out["mean_d"], out["sd_d"])
    out["rop"] = lead_mean * out["mean_d"] + out["ss"]
    out["order_up_to"] = (lead_mean + REVIEW_PERIOD) * out["mean_d"] + out["ss"]
    return out


def pooled_store_ss(dc, z):
    """The store-level protection sized once, on aggregate demand.

    Same formula and same lead time as a store, applied to the four stores'
    combined demand instead of each store separately.
    """
    return safety_stock(z, STORE_LEAD_TIME, 0.0, dc["mean_d"], dc["sd_d"])


def build_policies(stats, dc, service_level=SERVICE_LEVEL,
                   lead_mean=DC_LEAD_MEAN, lead_sd=DC_LEAD_SD):
    """Policy A keeps safety stock at the stores, policy B keeps it at the DC.

    Under B the stores still hold cycle stock to cover the two day lead time;
    they just hold no buffer of their own.
    """
    z = z_for(service_level)

    a_store = store_levels(stats, z)
    a_store["policy"] = "A"

    b_store = a_store.copy()
    b_store["policy"] = "B"
    b_store["ss"] = 0.0
    b_store["rop"] = STORE_LEAD_TIME * b_store["mean_d"]
    b_store["order_up_to"] = (STORE_LEAD_TIME + REVIEW_PERIOD) * b_store["mean_d"]

    base_dc = dc_levels(dc, z, lead_mean, lead_sd)
    a_dc = base_dc.copy()
    a_dc["policy"] = "A"
    a_dc["pooled_ss"] = 0.0

    b_dc = base_dc.copy()
    b_dc["policy"] = "B"
    b_dc["pooled_ss"] = pooled_store_ss(dc, z)
    b_dc["ss"] = b_dc["ss"] + b_dc["pooled_ss"]
    b_dc["rop"] = b_dc["rop"] + b_dc["pooled_ss"]
    b_dc["order_up_to"] = b_dc["order_up_to"] + b_dc["pooled_ss"]

    stores = pd.concat([a_store, b_store], ignore_index=True)
    dcs = pd.concat([a_dc, b_dc], ignore_index=True)
    return stores, dcs


def holding_cost_per_unit_day(prices):
    """Daily holding cost per unit, per item and store, plus a DC rate.

    The DC rate is the mean of the four store prices, since the DC holds one
    undifferentiated pool.
    """
    store_rate = prices.copy()
    store_rate["hold_day"] = store_rate["avg_price"] * HOLDING_RATE / DAYS_PER_YEAR
    dc_rate = (store_rate.groupby("item_id", observed=True)["hold_day"]
               .mean().reset_index(name="hold_day"))
    return store_rate, dc_rate


def pooling_comparison(stats, dc, prices, service_level=SERVICE_LEVEL):
    """Actual saving from pooling store safety stock, against the sqrt(n) rule.

    The textbook saving assumes the stores are independent and identical. They
    are neither, so the gap between the two columns is the point of the table.
    """
    z = z_for(service_level)
    n = len(STORES)

    per_store = store_levels(stats, z)
    decentral = (per_store.groupby("item_id", observed=True)["ss"]
                 .sum().reset_index(name="ss_decentral"))

    pooled = dc[["item_id", "mean_d", "sd_d"]].copy()
    pooled["ss_pooled"] = pooled_store_ss(dc, z)

    out = decentral.merge(pooled[["item_id", "ss_pooled"]], on="item_id")
    out["actual_saving"] = 1 - out["ss_pooled"] / out["ss_decentral"]
    out["sqrt_n_saving"] = 1 - 1 / np.sqrt(n)
    out["gap"] = out["sqrt_n_saving"] - out["actual_saving"]

    sd_sum = (stats.groupby("item_id", observed=True)["sd_d"]
              .sum().reset_index(name="sum_store_sd"))
    out = out.merge(sd_sum, on="item_id")
    out = out.merge(dc[["item_id", "sd_d"]].rename(columns={"sd_d": "pooled_sd"}),
                    on="item_id")
    out = out.merge(stats[["item_id", "speed"]].drop_duplicates(), on="item_id")

    _, dc_rate = holding_cost_per_unit_day(prices)
    out = out.merge(dc_rate, on="item_id")
    out["annual_saving_usd"] = ((out["ss_decentral"] - out["ss_pooled"])
                                * out["hold_day"] * DAYS_PER_YEAR)
    return out.round(4)


def build(service_level=SERVICE_LEVEL, d=None, write=True,
          lead_mean=DC_LEAD_MEAN, lead_sd=DC_LEAD_SD):
    """d is a prebuilt demand dict; the service level sweep reuses one."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    if d is None:
        d = demand.build()
    stores, dcs = build_policies(d["stats"], d["dc"], service_level,
                                 lead_mean, lead_sd)
    pooling = pooling_comparison(d["stats"], d["dc"], d["prices"], service_level)

    if write:
        stores.round(4).to_csv(RESULTS / "policy_stores.csv", index=False)
        dcs.round(4).to_csv(RESULTS / "policy_dc.csv", index=False)
        pooling.to_csv(RESULTS / "pooling.csv", index=False)

    return {"demand": d, "stores": stores, "dc": dcs, "pooling": pooling}


if __name__ == "__main__":
    out = build()
    p = out["pooling"]

    print(f"service level {SERVICE_LEVEL:.0%}  z = {z_for(SERVICE_LEVEL):.3f}")
    print(f"store lead time {STORE_LEAD_TIME}d fixed, "
          f"DC lead time mean {DC_LEAD_MEAN}d sd {DC_LEAD_SD}d")
    print()

    print("safety stock units held, summed over the 30 items:")
    a = out["stores"].query("policy == 'A'")["ss"].sum()
    b = out["stores"].query("policy == 'B'")["ss"].sum()
    adc = out["dc"].query("policy == 'A'")["ss"].sum()
    bdc = out["dc"].query("policy == 'B'")["ss"].sum()
    print(f"  A  stores {a:8.1f}   DC {adc:8.1f}   total {a + adc:8.1f}")
    print(f"  B  stores {b:8.1f}   DC {bdc:8.1f}   total {b + bdc:8.1f}")
    print()

    print("pooling the store safety stock, by speed:")
    g = p.groupby("speed")[["actual_saving", "sqrt_n_saving", "gap",
                            "annual_saving_usd"]].mean().round(3)
    print(g.to_string())
    print()
    print(f"mean actual saving {p['actual_saving'].mean():.1%} "
          f"against the sqrt(n) rule's {p['sqrt_n_saving'].iloc[0]:.1%}")
    print(f"total annual holding saving across the 30 items "
          f"${p['annual_saving_usd'].sum():,.0f}")
    worst = p.sort_values("gap").iloc[-1]
    print(f"widest gap: {worst['item_id']} ({worst['speed']}), "
          f"actual {worst['actual_saving']:.1%} vs rule {worst['sqrt_n_saving']:.1%}")

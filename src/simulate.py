"""Daily two echelon simulation over the 182 day test window."""

from pathlib import Path

import numpy as np
import pandas as pd

import demand
import policy

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

SEED = 11


def lead_time_draws(n, rng, mean=policy.DC_LEAD_MEAN, sd=policy.DC_LEAD_SD):
    """One lead time per day the DC might order, drawn once and reused.

    Both policies see the same draws, so a difference between them is the
    policy and not the random numbers.
    """
    raw = rng.normal(mean, sd, size=n)
    return np.maximum(policy.DC_LEAD_MIN, np.rint(raw)).astype(int)


def simulate_item(dmat, s_store, s_dc, leads, init=None,
                  refit_every=None, refit_fn=None):
    """One item, four stores, one DC, day by day.

    dmat is (days, stores) of integer demand. init carries on hand and the
    arrival schedule from an earlier run, which is how Stage 6 projects the
    next fortnight from where the test window left off. Without it the
    network starts full and empty of orders.

    refit_fn, if given, is called every refit_every days with everything
    observed so far and returns replacement order up to levels. It is handed
    sales and demand separately because a real planner only sees sales.
    """
    T, n_stores = dmat.shape
    horizon = T + 60  # room for orders placed near the end to land

    store_oh = np.array(s_store, dtype=float)
    dc_oh = float(s_dc)
    store_in = np.zeros((horizon, n_stores))
    dc_in = np.zeros(horizon)

    if init is not None:
        store_oh = np.array(init["store_oh"], dtype=float)
        dc_oh = float(init["dc_oh"])
        k = min(horizon, len(init["store_in"]))
        store_in[:k] = init["store_in"][:k]
        dc_in[:k] = init["dc_in"][:k]

    s_store = np.array(s_store, dtype=float)
    s_dc = float(s_dc)

    sales = np.zeros((T, n_stores))
    lost = np.zeros((T, n_stores))
    store_oh_log = np.zeros((T, n_stores))
    dc_oh_log = np.zeros(T)
    s_store_log = np.zeros((T, n_stores))
    s_dc_log = np.zeros(T)
    unfilled = np.zeros(T)
    stockout_days = np.zeros(n_stores)

    for t in range(T):
        store_oh += store_in[t]
        dc_oh += dc_in[t]

        d = dmat[t]
        sold = np.minimum(store_oh, d)
        sales[t] = sold
        lost[t] = d - sold
        store_oh -= sold
        stockout_days += (d > sold)

        # Replanning happens at review time, on what has been observed up to
        # and including today.
        if refit_fn is not None and refit_every and t > 0 and t % refit_every == 0:
            s_store, s_dc = refit_fn(t, sales[:t + 1], dmat[:t + 1])

        # Daily review at the stores. On order counts everything still in the
        # pipeline, otherwise the store reorders the same shortfall every day.
        on_order = store_in[t + 1:].sum(axis=0)
        want = np.maximum(0.0, np.ceil(s_store - (store_oh + on_order)))

        total = want.sum()
        if total > 0:
            if dc_oh >= total:
                ship = want
            else:
                # DC short: split what there is in proportion to what was
                # asked for. Whatever is left unshipped is simply not sent;
                # the store asks again tomorrow.
                ship = np.floor(want * (dc_oh / total))
            dc_oh -= ship.sum()
            unfilled[t] = total - ship.sum()
            arrive = t + policy.STORE_LEAD_TIME
            if arrive < horizon:
                store_in[arrive] += ship

        dc_on_order = dc_in[t + 1:].sum()
        dc_want = max(0.0, np.ceil(s_dc - (dc_oh + dc_on_order)))
        if dc_want > 0:
            arrive = t + int(leads[t])
            if arrive < horizon:
                dc_in[arrive] += dc_want

        store_oh_log[t] = store_oh
        dc_oh_log[t] = dc_oh
        s_store_log[t] = s_store
        s_dc_log[t] = s_dc

    return {
        "demand": dmat.sum(),
        "sales": sales.sum(),
        "lost": lost.sum(),
        "store_oh": store_oh_log,
        "dc_oh": dc_oh_log,
        "unfilled": unfilled.sum(),
        "lost_by_store": lost.sum(axis=0),
        "stockout_days": stockout_days.sum(),
        "days": T,
        # Position on the morning after the last test day, which is where the
        # exception report picks the network up.
        "end_store_oh": store_oh.copy(),
        "end_store_pipeline": store_in[T:].sum(axis=0),
        "end_dc_oh": dc_oh,
        "end_dc_pipeline": float(dc_in[T:].sum()),
        "end_store_in": store_in[T:].copy(),
        "end_dc_in": dc_in[T:].copy(),
        "s_store": s_store_log,
        "s_dc": s_dc_log,
    }


def demand_matrix(test_long, item_id, stores=policy.STORES):
    part = test_long[test_long["item_id"] == item_id]
    wide = part.pivot_table(index="date", columns="store_id", values="units",
                            aggfunc="sum").fillna(0)
    wide = wide.reindex(columns=stores, fill_value=0).sort_index()
    return wide.to_numpy(dtype=int)


def _levels(stores_df, dc_df, item_id, pol, store_list=policy.STORES):
    s = stores_df[(stores_df.item_id == item_id) & (stores_df.policy == pol)]
    s = s.set_index("store_id").reindex(store_list)
    d = dc_df[(dc_df.item_id == item_id) & (dc_df.policy == pol)].iloc[0]
    return s["order_up_to"].to_numpy(), float(d["order_up_to"])


def run(built, seed=SEED, dc_lead_mean=policy.DC_LEAD_MEAN,
        dc_lead_sd=policy.DC_LEAD_SD, demand_shock=None, label="base",
        refit_every=None, refit_factory=None):
    """Simulate every item under both policies.

    demand_shock is (start_day, length, multiplier) applied to all stores, or
    None. Stage 4 uses it. refit_factory(item_id, policy) returns the
    replanning function for that series, or None to leave levels frozen.
    """
    d = built["demand"]
    stores_df, dc_df = built["stores"], built["dc"]
    store_rate, dc_rate = policy.holding_cost_per_unit_day(d["prices"])
    store_rate = store_rate.set_index(["item_id", "store_id"])["hold_day"]
    dc_rate = dc_rate.set_index("item_id")["hold_day"]

    rng = np.random.default_rng(seed)
    rows, daily = [], []

    for item_id in d["items"]["item_id"]:
        dmat = demand_matrix(d["test_long"], item_id)
        if demand_shock is not None:
            start, length, mult = demand_shock
            dmat = dmat.copy()
            dmat[start:start + length] = np.rint(
                dmat[start:start + length] * mult).astype(int)

        leads = lead_time_draws(len(dmat), rng, dc_lead_mean, dc_lead_sd)
        rates = np.array([store_rate.loc[(item_id, s)] for s in policy.STORES])

        for pol in ["A", "B"]:
            s_store, s_dc = _levels(stores_df, dc_df, item_id, pol)
            fn = refit_factory(item_id, pol) if refit_factory else None
            r = simulate_item(dmat, s_store, s_dc, leads,
                              refit_every=refit_every, refit_fn=fn)

            store_hold = (r["store_oh"] * rates).sum()
            dc_hold = r["dc_oh"].sum() * dc_rate.loc[item_id]
            rows.append({
                "scenario": label,
                "item_id": item_id,
                "policy": pol,
                "demand_units": int(r["demand"]),
                "sales_units": float(r["sales"]),
                "lost_units": float(r["lost"]),
                "fill_rate": float(r["sales"] / r["demand"]) if r["demand"] else np.nan,
                "unfilled_store_orders": float(r["unfilled"]),
                "store_stockout_days": float(r["stockout_days"]),
                "avg_store_oh": float(r["store_oh"].sum(axis=1).mean()),
                "avg_dc_oh": float(r["dc_oh"].mean()),
                "holding_cost": float(store_hold + dc_hold),
            })
            daily.append(pd.DataFrame({
                "scenario": label,
                "item_id": item_id,
                "policy": pol,
                "day": np.arange(r["days"]),
                "store_oh": r["store_oh"].sum(axis=1),
                "dc_oh": r["dc_oh"],
            }))

    return pd.DataFrame(rows), pd.concat(daily, ignore_index=True)


def sanity_check():
    """Constant demand and a fixed lead time must give a 100% fill rate.

    If any ordering or arrival step is off by a day this fails, which is the
    only reason the check exists.
    """
    T, n = 120, 4
    dmat = np.full((T, n), 5, dtype=int)
    mean_d = 5.0
    s_store = np.full(n, (policy.STORE_LEAD_TIME + policy.REVIEW_PERIOD) * mean_d)
    s_dc = (policy.DC_LEAD_MEAN + policy.REVIEW_PERIOD) * mean_d * n
    leads = np.full(T, policy.DC_LEAD_MEAN, dtype=int)

    r = simulate_item(dmat, s_store, s_dc, leads)
    fill = r["sales"] / r["demand"]
    assert fill == 1.0, f"fill rate {fill:.4f} with no variability anywhere"
    assert r["unfilled"] == 0, f"{r['unfilled']} units of store orders unfilled"
    return fill


def build():
    RESULTS.mkdir(parents=True, exist_ok=True)
    sanity_check()
    built = policy.build()
    results, daily = run(built)
    results.round(4).to_csv(RESULTS / "simulation.csv", index=False)
    daily.round(4).to_csv(RESULTS / "simulation_daily.csv", index=False)
    demand_drift(built, results).to_csv(RESULTS / "drift.csv", index=False)

    scen = scenarios(built)
    scen.round(4).to_csv(RESULTS / "scenarios.csv", index=False)

    sweep = service_sweep(built)
    sweep.round(4).to_csv(RESULTS / "tradeoff.csv", index=False)
    plot_tradeoff(sweep, RESULTS / "tradeoff.png")

    return built, results, daily, scen, sweep


def demand_drift(built, results):
    """Ratio of test mean demand to training mean demand, against fill rate.

    The policies are sized once on the training window and never updated, so
    an item whose demand level moved is mis-sized no matter how good the
    safety stock formula is. This table is how much of the service shortfall
    that explains.
    """
    d = built["demand"]
    tr = (d["train_long"].groupby(["item_id", "date"], observed=True)["units"]
          .sum().groupby("item_id").mean())
    te = (d["test_long"].groupby(["item_id", "date"], observed=True)["units"]
          .sum().groupby("item_id").mean())
    out = pd.DataFrame({"train_mean": tr, "test_mean": te})
    out["drift"] = out["test_mean"] / out["train_mean"]
    out = out.reset_index().merge(
        results[results.policy == "A"][["item_id", "fill_rate"]], on="item_id")
    out = out.merge(d["items"][["item_id", "speed"]], on="item_id")
    return out.round(4)


def scenarios(built):
    """Two what ifs, both run against the policy as it was already planned.

    The question is what the existing plan does when the world changes, so
    the levels are not recalculated. The replanned lead time case is included
    to price what it would have cost to see it coming.
    """
    out = []
    base, _ = run(built, label="base")
    out.append(base)

    # The long supplier leg gets twice as slow and twice as erratic.
    slow, _ = run(built, dc_lead_mean=2 * policy.DC_LEAD_MEAN,
                  dc_lead_sd=2 * policy.DC_LEAD_SD, label="dc_lead_doubled")
    out.append(slow)

    replanned = policy.build(d=built["demand"], write=False,
                             lead_mean=2 * policy.DC_LEAD_MEAN,
                             lead_sd=2 * policy.DC_LEAD_SD)
    fixed, _ = run(replanned, dc_lead_mean=2 * policy.DC_LEAD_MEAN,
                   dc_lead_sd=2 * policy.DC_LEAD_SD,
                   label="dc_lead_doubled_replanned")
    out.append(fixed)

    # A fortnight of demand 50% above normal, halfway through the test window.
    start = (182 - 14) // 2
    spike, _ = run(built, demand_shock=(start, 14, 1.5), label="demand_spike")
    out.append(spike)

    return pd.concat(out, ignore_index=True)


def service_sweep(built, levels=np.arange(0.85, 0.991, 0.02)):
    """Re-plan at each target service level and simulate what actually lands."""
    d = built["demand"]
    rows = []
    for sl in levels:
        plan = policy.build(service_level=float(sl), d=d, write=False)
        res, _ = run(plan, label=f"sl_{sl:.2f}")
        g = summarise(res)
        for pol in ["A", "B"]:
            rows.append({
                "service_level": round(float(sl), 4),
                "policy": pol,
                "fill_rate": float(g.loc[pol, "fill_rate"]),
                "holding_cost": float(g.loc[pol, "holding"]),
                "lost_units": float(g.loc[pol, "lost"]),
                "avg_inventory": float(g.loc[pol, "avg_store_oh"]
                                       + g.loc[pol, "avg_dc_oh"]),
            })
    return pd.DataFrame(rows)


def plot_tradeoff(sweep, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for pol, marker in [("A", "o"), ("B", "s")]:
        s = sweep[sweep.policy == pol]
        axes[0].plot(s["service_level"] * 100, s["fill_rate"] * 100,
                     marker=marker, label=f"policy {pol}")
        axes[1].plot(s["holding_cost"], s["fill_rate"] * 100,
                     marker=marker, label=f"policy {pol}")

    lo = sweep["service_level"].min() * 100
    hi = sweep["service_level"].max() * 100
    axes[0].plot([lo, hi], [lo, hi], ls="--", c="grey", lw=1,
                 label="target met exactly")
    axes[0].set_xlabel("target cycle service level (%)")
    axes[0].set_ylabel("achieved fill rate (%)")
    axes[0].set_title("What the target buys")
    axes[0].legend()

    axes[1].set_xlabel("holding cost over 182 days ($)")
    axes[1].set_ylabel("achieved fill rate (%)")
    axes[1].set_title("Cost of service")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return path


def summarise(results):
    g = results.groupby("policy").agg(
        demand=("demand_units", "sum"),
        lost=("lost_units", "sum"),
        holding=("holding_cost", "sum"),
        avg_store_oh=("avg_store_oh", "sum"),
        avg_dc_oh=("avg_dc_oh", "sum"),
        unfilled=("unfilled_store_orders", "sum"),
    )
    g["fill_rate"] = 1 - g["lost"] / g["demand"]
    return g


if __name__ == "__main__":
    print(f"sanity check passed, fill rate {sanity_check():.4f}")
    built, results, daily, scen, sweep = build()

    g = summarise(results)
    print()
    print("182 test days, 30 items, 4 stores:")
    print(g.round(2).to_string())
    print()

    merged = results.merge(built["demand"]["items"][["item_id", "speed"]], on="item_id")
    by_speed = merged.pivot_table(index="speed", columns="policy",
                                  values=["fill_rate", "holding_cost"])
    print(by_speed.round(4).to_string())
    print()

    a = g.loc["A"]
    b = g.loc["B"]
    print(f"fill rate   A {a['fill_rate']:.3%}   B {b['fill_rate']:.3%}")
    print(f"holding     A ${a['holding']:,.2f}   B ${b['holding']:,.2f}  "
          f"({(b['holding'] / a['holding'] - 1):+.1%})")
    print(f"lost units  A {a['lost']:,.0f}   B {b['lost']:,.0f}")
    print()

    drift = demand_drift(built, results)
    rho = drift["drift"].corr(drift["fill_rate"], method="spearman")
    print(f"demand drift vs fill rate under A: spearman {rho:.3f} over 30 items")
    stable = drift[drift["drift"] <= 1.25]
    moved = drift[drift["drift"] > 1.25]
    print(f"  {len(stable)} items with test demand within 1.25x of training: "
          f"mean fill {stable['fill_rate'].mean():.1%}")
    print(f"  {len(moved)} items where demand grew more than that:          "
          f"mean fill {moved['fill_rate'].mean():.1%}")
    print()

    print("scenarios:")
    s = scen.groupby(["scenario", "policy"]).agg(
        demand=("demand_units", "sum"), lost=("lost_units", "sum"),
        holding=("holding_cost", "sum"))
    s["fill_rate"] = 1 - s["lost"] / s["demand"]
    print(s[["fill_rate", "holding", "lost"]].round(3).to_string())
    print()

    print("service level sweep, policy A:")
    sa = sweep[sweep.policy == "A"]
    print(sa[["service_level", "fill_rate", "holding_cost",
              "lost_units"]].round(3).to_string(index=False))
    print()
    span = sa.iloc[-1]
    first = sa.iloc[0]
    print(f"raising the target from {first['service_level']:.0%} to "
          f"{span['service_level']:.0%} moved the achieved fill rate "
          f"{first['fill_rate']:.1%} -> {span['fill_rate']:.1%} "
          f"and holding cost ${first['holding_cost']:.0f} -> "
          f"${span['holding_cost']:.0f}")
    print(f"tradeoff plot -> {RESULTS / 'tradeoff.png'}")

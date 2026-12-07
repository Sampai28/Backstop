"""Re-plan the policy on a rolling window instead of freezing it for 182 days.

The base model fits a mean and a standard deviation once and never touches
them again, and the drift analysis showed that is where the service went. This
re-estimates from a trailing window every few weeks and re-derives the order up
to levels from whatever has been observed by then.

Two versions of "observed" are run, because they are not the same thing. A
planner sees sales. Sales are censored by stockouts, so an item that has been
short looks smaller than it is, which shrinks its safety stock, which makes it
shorter still.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import policy
import simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

# Four weeks between replans. Monthly is what a planning team would actually
# run, and it is long enough that the re-fit is not just chasing noise.
REFIT_EVERY = 28

# Thirteen weeks of history. Long enough for a usable sd on intermittent
# items, short enough to notice a level change within a quarter.
WINDOW = 91

# Longest history any configuration asks for, so the training tail is cut once.
MAX_WINDOW = 182


def training_tails(d, days=MAX_WINDOW):
    """Last days of training demand per item, shaped (days, stores).

    The re-fit needs history from before the test window starts, otherwise its
    first estimate would rest on a handful of days.
    """
    tails = {}
    for item_id in d["items"]["item_id"]:
        part = d["train_long"][d["train_long"]["item_id"] == item_id]
        wide = part.pivot_table(index="date", columns="store_id",
                                values="units", aggfunc="sum").fillna(0)
        wide = wide.reindex(columns=policy.STORES, fill_value=0).sort_index()
        tails[item_id] = wide.to_numpy(dtype=float)[-days:]
    return tails


def levels_from_window(w, z, pol):
    """Order up to levels from a window of observations, shaped (days, stores).

    Same formulas as policy.py. They are repeated rather than imported because
    these take an observation window instead of a fitted table, and wiring the
    table version to accept arrays made both harder to read.
    """
    mean = w.mean(axis=0)
    sd = w.std(axis=0, ddof=1)

    agg = w.sum(axis=1)
    mean_agg = float(agg.mean())
    sd_agg = float(agg.std(ddof=1))

    lead = policy.STORE_LEAD_TIME
    review = policy.REVIEW_PERIOD

    if pol == "A":
        s_store = (lead + review) * mean + z * np.sqrt(lead) * sd
    else:
        s_store = (lead + review) * mean

    ss_dc = policy.safety_stock(z, policy.DC_LEAD_MEAN, policy.DC_LEAD_SD,
                                mean_agg, sd_agg)
    s_dc = (policy.DC_LEAD_MEAN + review) * mean_agg + ss_dc
    if pol == "B":
        s_dc += z * np.sqrt(lead) * sd_agg

    return s_store, float(s_dc)


def make_factory(tails, z, signal="sales", window=WINDOW):
    """Build the replanning callback for each item and policy.

    signal picks what the planner is allowed to see: "sales" is the honest
    case, "demand" is the upper bound where nothing is censored.
    """
    def factory(item_id, pol):
        tail = tails[item_id]

        def refit(t, sales_hist, demand_hist):
            obs = sales_hist if signal == "sales" else demand_hist
            combined = np.vstack([tail, np.asarray(obs, dtype=float)])
            return levels_from_window(combined[-window:], z, pol)

        return refit
    return factory


def compare(built, windows=(28, 56, 91, 182), cadences=(7, 14, 28, 56),
            service_level=policy.SERVICE_LEVEL):
    """Frozen against rolling, for both signals, over windows and cadences."""
    d = built["demand"]
    tails = training_tails(d)
    z = policy.z_for(service_level)
    rows = []

    base, _ = simulate.run(built, label="frozen")
    for pol, g in simulate.summarise(base).iterrows():
        rows.append({"mode": "frozen", "signal": "none", "window": np.nan,
                     "refit_every": np.nan, "policy": pol,
                     "fill_rate": g["fill_rate"], "holding": g["holding"],
                     "lost": g["lost"]})

    for signal in ["sales", "demand"]:
        for w in windows:
            res, _ = simulate.run(
                built, label=f"refit_{signal}_w{w}",
                refit_every=REFIT_EVERY,
                refit_factory=make_factory(tails, z, signal, w))
            for pol, g in simulate.summarise(res).iterrows():
                rows.append({"mode": "rolling", "signal": signal, "window": w,
                             "refit_every": REFIT_EVERY, "policy": pol,
                             "fill_rate": g["fill_rate"],
                             "holding": g["holding"], "lost": g["lost"]})

        for every in cadences:
            if every == REFIT_EVERY:
                continue
            res, _ = simulate.run(
                built, label=f"refit_{signal}_e{every}",
                refit_every=every,
                refit_factory=make_factory(tails, z, signal, WINDOW))
            for pol, g in simulate.summarise(res).iterrows():
                rows.append({"mode": "rolling", "signal": signal,
                             "window": WINDOW, "refit_every": every,
                             "policy": pol, "fill_rate": g["fill_rate"],
                             "holding": g["holding"], "lost": g["lost"]})

    return pd.DataFrame(rows)


def per_item(built, signal="sales", service_level=policy.SERVICE_LEVEL):
    """Item level before and after, to check the gain lands on drifted items."""
    d = built["demand"]
    tails = training_tails(d)
    z = policy.z_for(service_level)

    base, _ = simulate.run(built, label="frozen")
    roll, _ = simulate.run(built, label="rolling", refit_every=REFIT_EVERY,
                           refit_factory=make_factory(tails, z, signal))

    cols = ["item_id", "policy", "fill_rate", "holding_cost"]
    out = base[cols].merge(roll[cols], on=["item_id", "policy"],
                           suffixes=("_frozen", "_rolling"))
    out["fill_gain"] = out["fill_rate_rolling"] - out["fill_rate_frozen"]

    drift = simulate.demand_drift(built, base)[["item_id", "drift", "speed"]]
    return out.merge(drift, on="item_id").round(4)


def plot(table, items, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = table[table.policy == "A"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    frozen = a[a["mode"] == "frozen"].iloc[0]
    axes[0].scatter([frozen["holding"]], [frozen["fill_rate"] * 100],
                    c="black", marker="X", s=90, label="frozen", zorder=3)
    for signal, c in [("sales", "tab:orange"), ("demand", "tab:blue")]:
        s = a[(a["mode"] == "rolling") & (a.signal == signal)]
        axes[0].scatter(s["holding"], s["fill_rate"] * 100, c=c, alpha=0.8,
                        label=f"rolling, {signal}")
    axes[0].set_xlabel("holding cost over 182 days ($)")
    axes[0].set_ylabel("fill rate (%)")
    axes[0].set_title("Every re-fit setting against the frozen plan")
    axes[0].legend()

    ia = items[items.policy == "A"]
    axes[1].scatter(ia["drift"], ia["fill_gain"] * 100, c="tab:green")
    axes[1].axhline(0, c="grey", lw=1)
    axes[1].axvline(1.0, c="grey", lw=1, ls="--")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("test demand / fitted demand (log scale)")
    axes[1].set_ylabel("change in fill rate (points)")
    axes[1].set_title("Who the re-fit helps")

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return path


def build():
    RESULTS.mkdir(parents=True, exist_ok=True)
    built = policy.build()
    table = compare(built)
    items = per_item(built)
    table.round(4).to_csv(RESULTS / "refit.csv", index=False)
    items.to_csv(RESULTS / "refit_by_item.csv", index=False)
    plot(table, items, RESULTS / "refit.png")
    return built, table, items


if __name__ == "__main__":
    built, table, items = build()
    a = table[table.policy == "A"]

    frozen = a[a["mode"] == "frozen"].iloc[0]
    print(f"frozen policy A: fill {frozen['fill_rate']:.1%}, "
          f"holding ${frozen['holding']:.0f}")
    print()

    print(f"rolling re-fit every {REFIT_EVERY} days, by window length:")
    w = a[(a["mode"] == "rolling") & (a["refit_every"] == REFIT_EVERY)]
    print(w[["signal", "window", "fill_rate", "holding", "lost"]]
          .sort_values(["signal", "window"]).round(3).to_string(index=False))
    print()

    print(f"rolling re-fit on a {WINDOW} day window, by cadence:")
    c = a[(a["mode"] == "rolling") & (a["window"] == WINDOW)]
    print(c[["signal", "refit_every", "fill_rate", "holding", "lost"]]
          .sort_values(["signal", "refit_every"]).round(3).to_string(index=False))
    print()

    print("what censoring costs, at the same window:")
    pen = w.pivot_table(index="window", columns="signal", values="fill_rate")
    pen["penalty_points"] = (pen["demand"] - pen["sales"]) * 100
    print(pen.round(3).to_string())
    print()

    headline = w[(w.signal == "sales") & (w.window == WINDOW)].iloc[0]
    print(f"recommended setting, {WINDOW} day window re-fit every "
          f"{REFIT_EVERY} days on observed sales:")
    print(f"  fill {frozen['fill_rate']:.1%} -> {headline['fill_rate']:.1%} "
          f"({(headline['fill_rate'] - frozen['fill_rate']) * 100:+.1f} points)")
    print(f"  holding ${frozen['holding']:.0f} -> ${headline['holding']:.0f} "
          f"({headline['holding'] / frozen['holding'] - 1:+.1%})")
    print()

    ia = items[items.policy == "A"]
    drifted = ia[ia["drift"] > 1.25]
    stable = ia[ia["drift"] <= 1.25]
    print(f"fill rate gain on the {len(drifted)} drifted items: "
          f"{drifted['fill_gain'].mean():+.1%}")
    print(f"fill rate gain on the {len(stable)} stable items:  "
          f"{stable['fill_gain'].mean():+.1%}")
    print(f"correlation between drift and gain: "
          f"{ia['drift'].corr(ia['fill_gain'], method='spearman'):.3f}")

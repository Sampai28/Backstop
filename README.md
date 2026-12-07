# Backstop

I built a two echelon inventory model on the M5 retail dataset to answer one
question: if you hold safety stock for four stores, is it cheaper to keep it at
the stores or pool it at the warehouse?

The textbook answer is pool it, and you save about 30 percent. I got a more
complicated answer, and then a better question.

## The setup

One California warehouse supplies four stores (CA_1 to CA_4). The warehouse
orders from a supplier on a lead time that averages 10 days with a standard
deviation of 3. Stores are replenished from the warehouse in a fixed 2 days.
Everything is reviewed daily, demand that cannot be met is lost rather than
backordered, and when the warehouse is short it splits what it has across the
store orders in proportion to what they asked for.

I picked 30 items by ranking every CA item on mean daily sales, cutting the
ranking into thirds, and taking 10 from each third with a fixed seed. Items with
no sales in the last year of the fitting window are skipped. Policies are fitted
on everything up to the last 182 days and tested on those 182 days.

Policy A gives every store its own safety stock. Policy B strips the store
buffers out and holds the equivalent protection at the warehouse. Both use
`z * sqrt(L * sd_d^2 + mean_d^2 * sd_L^2)` at a 95 percent cycle service target.

## What came out

| | Policy A | Policy B |
|---|---|---|
| fill rate over 182 days | 85.0% | 68.0% |
| holding cost | $438 | $506 |
| units of demand lost | 4,919 | 10,538 |

Policy B loses on both counts, which is not what the pooling argument predicts.
It holds less safety stock on paper, 1,416 units against 1,598, but it ends up
sitting on more inventory in practice and still serves worse.

On the pooling arithmetic itself, consolidating the store safety stock cuts it
by 37.9 percent. The square root of n rule says 50 percent for four locations.
The gap is store to store correlation, which averages 0.22 for the fast movers
and does not disappear the way the rule assumes. For HOUSEHOLD_1_254 the real
saving is 20.1 percent against a predicted 50.

In cash the whole exercise is worth about $95 a year across all 30 items. These
are cheap grocery and household goods and the safety stock on them is not where
the money is. I would not have known that without costing it out.

## What surprised me

Pooling made service worse, not just cheaper. I expected B to trade a little
service for a real cost saving. Instead the pooled stock is two days away from
the demand by construction, so when a store has a bad week the warehouse cannot
react inside the store lead time. Centralising inventory only helps if you can
also ship faster, and nothing in the pooling formula tells you that.

Raising the service target barely helps. Going from an 85 percent target to 99
percent moved the achieved fill rate from 78.3 to 90.3 and added 74 percent to
the holding bill. The target is never met at any setting. For Policy B the line
is almost flat, because the store lead time binds and no amount of warehouse
stock relieves it.

The reason the targets are missed is forecast drift, not the safety stock maths.
Ranking the 30 items by how much their demand moved between the fitting window
and the test window gives a Spearman correlation of -0.80 against fill rate. The
15 items whose demand stayed within 1.25x of their fitted mean averaged 94.1
percent, which is the 95 percent target hit almost exactly. The other 15
averaged 71.7 percent. HOUSEHOLD_1_402 sold 7.5 times more in the test window
than it had been fitted on and reached 27 percent. Safety stock protects against
variation around a mean. It does nothing when the mean itself moves, and half my
items moved.

## Fixing the forecast instead of the safety stock

That finding is actionable, so I built the fix. `src/refit.py` re-estimates the
mean and standard deviation from a trailing window every few weeks and re-derives
the order up to levels, instead of freezing them for six months.

Re-fitting on a 91 day window every 28 days takes Policy A from 85.0 to 91.6
percent, for 30 percent more holding cost. The gain lands exactly where the
drift analysis said it would: the 15 drifted items gain 14.7 points, the 15
stable items lose 3.1, and the correlation between an item's drift and its
improvement is 0.89. Re-fitting a series that had not moved only adds estimation
noise, which is the honest cost of the policy.

The part I did not expect is that it matters a great deal what the planner is
allowed to see. A planner sees sales, and sales are censored by stockouts, so an
item that has been short looks smaller than it is, which shrinks its safety
stock, which makes it shorter still. Running the same re-fit on true demand
rather than observed sales is worth another 2.0 points at a 91 day window. The
penalty shrinks to 0.9 points at 182 days, because a longer window still
contains history from before the item went short. A short window on censored
sales locks the mistake in, which is the opposite of the advice you would give
if you only thought about responsiveness.

Re-fitting weekly rather than monthly reaches 93.2 percent, so cadence is worth
more than window length here. Whether that is worth the planning effort is a
question this model cannot answer, because it still has no stockout cost.

Re-fitting is not free for every item. Three of the 30 lose more than 10 points,
the worst being FOODS_2_190 at 13.6 points, where re-estimating a short and
mostly zero series moves the levels around more than the signal justifies. One
of those three is not really a loss: FOODS_3_454 sold a third less than it had
been fitted on, and the re-fit correctly cut its stock, giving up 11 points of
fill to nearly halve what it costs to hold. Without a stockout price I cannot
say whether that was a good trade, which is the same gap that stops this model
choosing a service level.

## Stress tests

Doubling the supplier lead time to a mean of 20 and sd of 6, without changing
the plan, drops Policy A from 85.0 to 64.6 percent. Holding cost falls too,
which looks like a saving and is not, it is stock stuck in transit and shelves
sitting empty. Re planning at the longer lead time recovers service to 83.5
percent but costs 48 percent more to hold, $647 against $438. That number is the
honest price of the supplier getting slower.

A 50 percent demand spike for 14 days in the middle of the test window costs
less than I expected, 85.0 down to 83.3 percent. The network is already short on
half the items, so a fortnight of extra demand does not change much.

## Exception report

`results/exceptions.csv` ranks all 150 item and location pairs by the
probability of stocking out in the next 14 days, projected forward 300 times
from where the simulation ended using the last 8 weeks as the run rate. It flags
79 as at risk and 1 as excess, an item with no sales at all in 8 weeks. Flagging
53 percent of the network is not a usable alert on its own. What makes it useful
is the ranking, and the top of that list is the drifted items.

## Running it

```
pip install pandas numpy scipy matplotlib
python src/demand.py
python src/policy.py
python src/simulate.py
python src/exceptions.py
python src/refit.py
```

M5 CSVs go in `data/raw/`. The simulator has a sanity check that runs first:
with constant demand and no lead time variability it must return a 100 percent
fill rate, which catches any off by one in the ordering and arrival steps.

## Not built yet

- A real forecast. The re-fit is a trailing mean, so it has no trend, no
  seasonality and no promotion effect, and it cannot anticipate anything.
- A demand model that suits intermittent items. The normal approximation is
  doing badly on the slow movers, which have coefficients of variation above 3.8
  and are zero on 88 percent of days.
- Stockout cost. I measure lost units but never price them, so there is no
  total cost to optimise and no way to say what service level is correct, or
  whether re-fitting weekly is worth what it costs.
- Backorders at the warehouse. An unfilled store order is dropped and reissued
  the next day rather than queued.
- More than one warehouse, and anything about transport cost or order batching.

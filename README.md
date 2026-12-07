# Backstop

I built a two echelon inventory model on the M5 retail dataset to answer one
question: if you hold safety stock for four stores, is it cheaper to keep it at
the stores or pool it at the warehouse?

The textbook answer is pool it, and you save about 30 percent. I got a more
complicated answer.

## The setup

One California warehouse supplies four stores (CA_1 to CA_4). The warehouse
orders from a supplier on a lead time that averages 10 days with a standard
deviation of 3. Stores are replenished from the warehouse in a fixed 2 days.
Everything is reviewed daily, demand that cannot be met is lost rather than
backordered, and when the warehouse is short it splits what it has across the
store orders in proportion to what they asked for.

I picked 30 items by ranking every CA item on mean daily sales, cutting the
ranking into thirds, and taking 10 from each third with a fixed seed. Items with
no sales in the last year are skipped. Policies are fitted on everything up to
the last 182 days and tested on those 182 days.

Policy A gives every store its own safety stock. Policy B strips the store
buffers out and holds the equivalent protection at the warehouse. Both use
`z * sqrt(L * sd_d^2 + mean_d^2 * sd_L^2)` at a 95 percent cycle service target.

## What came out

| | Policy A | Policy B |
|---|---|---|
| fill rate over 182 days | 79.9% | 65.3% |
| holding cost | $485 | $543 |
| units of demand lost | 6,577 | 11,379 |

Policy B loses on both counts, which is not what the pooling argument predicts.
It holds less safety stock on paper, 1,433 units against 1,615, but it ends up
sitting on more inventory in practice and still serves worse.

On the pooling arithmetic itself, consolidating the store safety stock cuts it
by 37.7 percent. The square root of n rule says 50 percent for four locations.
The gap is store to store correlation, which averages 0.2 for the fast movers
and does not disappear the way the rule assumes. For FOODS_3_787 the real saving
is 16.5 percent against a predicted 50.

In cash the whole exercise is worth about $100 a year across all 30 items. These
are cheap grocery and household goods and the safety stock on them is not where
the money is. I would not have known that without costing it out.

## What surprised me

Pooling made service worse, not just cheaper. I expected B to trade a little
service for a real cost saving. Instead the pooled stock is two days away from
the demand by construction, so when a store has a bad week the warehouse cannot
react inside the store lead time. Centralising inventory only helps if you can
also ship faster, and nothing in the pooling formula tells you that.

Raising the service target barely helps. Going from an 85 percent target to 99
percent moved the achieved fill rate from 73.7 to 85.1 and added 69 percent to
the holding bill. The target is never met at any setting. For Policy B the line
is almost flat, because the store lead time binds and no amount of warehouse
stock relieves it.

The reason the targets are missed is forecast drift, not the safety stock maths.
Ranking the 30 items by how much their demand moved between the fitting window
and the test window gives a Spearman correlation of -0.89 against fill rate. The
15 items whose demand stayed within 1.25x of their fitted mean averaged 94.5
percent, which is the 95 percent target hit almost exactly. The other 15
averaged 65.1 percent. HOBBIES_1_211 sold 6.4 times more in the test window than
it had been fitted on and reached 34 percent. Safety stock protects against
variation around a mean. It does nothing when the mean itself moves, and half my
items moved.

## Stress tests

Doubling the supplier lead time to a mean of 20 and sd of 6, without changing
the plan, drops Policy A from 79.9 to 62.1 percent. Holding cost falls too,
which looks like a saving and is not, it is stock stuck in transit and shelves
sitting empty. Re planning at the longer lead time recovers service to 78.9
percent but costs 50 percent more to hold, $727 against $485. That number is the
honest price of the supplier getting slower.

A 50 percent demand spike for 14 days in the middle of the test window costs
less than I expected, 79.9 down to 78.3 percent. The network is already short on
half the items, so a fortnight of extra demand does not change much.

## Exception report

`results/exceptions.csv` ranks all 150 item and location pairs by the
probability of stocking out in the next 14 days, projected forward 300 times
from where the simulation ended using the last 8 weeks as the run rate. It flags
91 as at risk and 2 as excess, both of which are items with no sales at all in
8 weeks. Flagging 62 percent of the network is not a usable alert on its own.
What makes it useful is the ranking, and the top of that list is the drifted
items.

## Running it

```
pip install pandas numpy scipy matplotlib
python src/demand.py
python src/policy.py
python src/simulate.py
python src/exceptions.py
```

M5 CSVs go in `data/raw/`. The simulator has a sanity check that runs first:
with constant demand and no lead time variability it must return a 100 percent
fill rate, which catches any off by one in the ordering and arrival steps.

## Not built yet

- Any forecasting. Demand is a fitted mean and standard deviation, held fixed
  for 182 days. Given what the drift analysis found, a rolling re-fit is the
  single change most likely to improve service.
- A demand model that suits intermittent items. The normal approximation is
  doing badly on the slow movers, which have coefficients of variation above 4
  and are zero on 88 percent of days.
- Stockout cost. I measure lost units but never price them, so there is no
  total cost to optimise and no way to say what service level is correct.
- Backorders at the warehouse. An unfilled store order is dropped and reissued
  the next day rather than queued.
- More than one warehouse, and anything about transport cost or order batching.

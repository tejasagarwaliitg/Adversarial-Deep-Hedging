# Adversarial Deep Hedging

**When is a better hedge worth another trade?**

I trained a neural network to hedge NIFTY calls against a second network that learns to make hedging difficult. The biggest gain in two historical replays came from a simpler decision. I stopped trading every small change in the hedge.

| Adversarial hedge · 4–5 February 2026 | No band | 0.02 delta band | Change |
|---|---:|---:|---:|
| Futures orders | 259 | 28 | −89.2% |
| Estimated costs | ₹1,16,050 | ₹62,558 | −46.1% |
| Gross P&L | ₹2,24,881 | ₹2,52,629 | +₹27,749 |
| **Net P&L** | **₹1,08,831** | **₹1,90,071** | **+74.6%** |

**Where did the extra ₹81,240 come from?** About ₹53,492 came from lower costs. The other ₹27,749 came from holding different futures positions as prices moved. That second effect can reverse. In the adversarial stress test the band increased tail losses. Figures are rounded independently.

[Compare models](#four-models-on-the-same-trades) · [Robustness](#robustness-under-stress) · [Margin](#how-much-capital) · [Costs](#what-each-trade-costs) · [Reproduce](#run-the-saved-models)

## The sparsification rule I added

I introduced a **no-trade band** around the executed hedge. The network still makes a decision every minute. The threshold is an absolute change in delta, not a 2% move in the NIFTY price.

> Suppose I hold 50 futures lots against 100 short call lots. A target of 0.51 or 0.52 leaves the hedge at 50. A target of 0.53 triggers a purchase of three lots. The next comparison starts from 53.

I compare the unrounded target with the actual holding. When the gap exceeds 0.02, I trade to the nearest whole lot. Otherwise I keep the existing position. Entry and liquidation are mandatory. Applying the rule after training lets me test both execution rules with the same weights.

## Four models on the same trades

![Combined net P&L across both sessions](comparison.png)

Each arrow shows **no band → 0.02 band**. Figures cover both sessions. Futures orders include split orders. Option orders add eight per day under either rule.

| Hedge | Net P&L | Estimated costs | Futures orders |
|---|---:|---:|---:|
| Black–Scholes | ₹1,11,219 → ₹1,86,242 | ₹1,12,192 → ₹61,155 | 246 → 25 |
| GBM Hedger RNN | ₹1,19,310 → ₹1,62,367 | ₹1,04,908 → ₹63,066 | 220 → 31 |
| More Experienced Hedger | −₹1,36,172 → −₹13,971 | ₹3,88,840 → ₹2,69,408 | 560 → 137 |
| Adversarial Deep Hedger (ADH) | ₹1,08,831 → **₹1,90,071** | ₹1,16,050 → ₹62,558 | 259 → 28 |

With the same band, ADH finished only **₹3,830 ahead of Black–Scholes**. Without the band the GBM RNN led. The execution rule mattered more than the gap between the top two banded strategies.

<details>
<summary>Daily net P&L, drawdown and comparison limits</summary>

| Model | 4 Feb net ₹ | 5 Feb net ₹ | Largest intraday drawdown ₹ |
|---|---:|---:|---:|
| Black–Scholes | 25,374 → 59,645 | 85,845 → 1,26,597 | 1,22,589 → 1,17,229 |
| GBM RNN | 20,776 → 51,105 | 98,533 → 1,11,262 | 1,22,974 → 1,18,131 |
| More Experienced | −80,105 → −22,508 | −56,066 → 8,537 | 1,45,643 → 1,34,455 |
| ADH | 27,124 → 68,366 | 81,707 → 1,21,705 | 1,19,854 → 1,15,235 |

[All 16 replay rows](comparison.csv) include each charge. Drawdown is the largest fall from a running peak of marked net P&L starting at zero each day.

All four policies share the same evaluation clock, quotes and charges. Training differed. The earlier RNNs used 50 intervals, a one-day horizon, 60% volatility for delta, a flat 10 bp fee and three epochs. They receive the new evaluation delta, but only ADH takes time as a separate input. This tests transfer of saved policies. It cannot isolate the effect of architecture.

</details>

## Robustness under stress

**95% CVaR loss** averages the worst 500 of 10,000 outcomes per scenario, in rupees per underlying unit after fees. Lower is better. Arrows again show **no band → 0.02 band**.

| Model | GBM | ±2% jump | Learned opponent |
|---|---:|---:|---:|
| Black–Scholes | 21.24 → **17.81** | 109.09 → 106.03 | 131.21 → 142.71 |
| GBM RNN | 30.14 → 26.15 | 114.12 → 111.69 | 135.05 → 149.13 |
| More Experienced | 85.41 → 77.88 | 187.99 → 180.44 | 218.32 → 224.33 |
| ADH | 21.50 → 18.10 | 108.26 → **105.23** | **125.07** → 136.96 |

- **Black–Scholes** had the lowest GBM tail loss under both execution rules.
- **GBM RNN** had the lowest mean loss on banded GBM paths (₹8.24), but its worst 5% were costlier than Black–Scholes.
- **More Experienced** had the highest tail loss in every scenario. In the historical replays its fees exceeded gross profits.
- **ADH** had the lowest tail loss under the jump and learned opponent. The band improved its GBM tail loss by 15.8% but worsened it by 9.5% against the generator.

[compare.py](compare.py) uses identical draws for all policies. GBM starts at strike with zero drift and 20% annual volatility. The jump set reuses those paths, permanently multiplying prices from interval 187 by 1.02 or 0.98, equally split for each maturity. Generator paths use fresh innovations from the selected ADH opponent. The three sets are not 30,000 independent trials. Seeds are 926 for GBM and [926, 0] for TensorFlow noise. See [all mean and tail losses](robustness.csv).

## How I got here

### 1. Why did a delta hedge lose money?

I started by selling a European call in a simulator and buying enough of the underlying to offset its Black–Scholes delta. I expected a small hedging error. What surprised me was how much of the loss came from trading. In an early 50-interval experiment, the average net loss was ₹84.92 per unit and average fees were ₹85.01. Even when the price model was right, following every change in delta was expensive.

### 2. Could a recurrent network learn when to trade?

I generated 1,000 price paths with geometric Brownian motion (GBM). That kept the market assumptions familiar while I changed the trading rule. Instead of learning a hedge from scratch, the network learned a correction to Black–Scholes delta. Feeding the previous holding back into the next decision made the policy recurrent. Two traders looking at the same price might reasonably trade different amounts if they already hold different positions.

### 3. Would harder training paths make a better hedger?

I froze a trained market generator, sampled 10,000 paths from it and trained a separate RNN on that fixed dataset. I called it the *More Experienced Hedger*. On the same 10,000 fresh GBM paths, its average loss in the worst 5% of cases was ₹572.87 per unit, compared with ₹209.23 for the smaller GBM-trained RNN. Both the training distribution and the sample count changed, so I couldn't attribute the difference to either alone.

That result changed the question. **What if the market generator could respond to the hedge as it learned?**

These early figures come from a separate 50-interval prototype with a flat 10 bp fee. The comparison above evaluates those earlier weights under the intraday rules. Its costs and time horizon differ, so the two sets of numbers are not directly comparable.

### 4. From a fixed dataset to an adversarial game

[Hirano, Minami and Imajo (2023), sections 4–6](https://arxiv.org/pdf/2307.13217) gave me a way to formulate that question. At each minute, the generator uses the last price, its memory and fresh noise to produce the next price. The hedger sees only information available when it trades. The generator tries to increase losses in the worst 5% of paths, and the hedger tries to reduce them. I kept the paper's five hedger updates per generator update and its use of Brownian validation paths to select a checkpoint.

## Why 100 lots?

I sell **100 lots of the NIFTY 25,700 call**, each representing 65 units, and hedge with monthly futures. Each futures lot moves the hedge ratio by 0.01. This makes a two-delta-point band meaningful with integer trades. Against one option lot, a target of 0.53 would round to one whole futures lot.

At 25,700 the 6,500 units represent **₹16.705 crore** of underlying notional before delta adjustment. This sizing choice is for simulation.

## How much capital?

**The total minimum margin cannot be reconstructed from quotes alone.** These are estimates of the extreme loss margin (ELM) component for ADH. They exclude historical portfolio initial margin calculated using SPAN.

| Session | Opening futures lots | Opening ELM | Peak ELM, no band | Peak ELM, band |
|---|---:|---:|---:|---:|
| 4 Feb | 55 | ₹51.86 lakh | ₹54.33 lakh | ₹53.99 lakh |
| 5 Feb | 58 | ₹52.95 lakh | ₹52.95 lakh | ₹52.95 lakh |

The [margin function](hedging/india.py) adds portfolio initial margin, ELM and applicable add-ons. For these near-the-money calls before expiry, modelled ELM is 2% × 65 × (100 × previous NIFTY close + absolute futures lots × current futures price). Prior closes were 25,727.55 and 25,776.00. No spread relief is assumed. Minute snapshots exclude intermediate child-order peaks. No collateral limit, margin calls or forced liquidation are simulated. I do not report return on margin.

## What each trade costs

The seller collects the opening premium and buys back the call at the close. The previous futures position earns the next price change.

```text
Gross P&L = 6,500 × (opening call premium − closing call premium)
          + 65 × sum(futures lots held × next futures price change)
Net P&L   = gross P&L − all option and futures charges
```

Turnover is 65 × absolute lots traded × execution price. Options use premium turnover. The February 2026 model splits orders at 27 lots because the 1,800-unit freeze allows 1,755 units per whole-lot order. Opening 100 lots takes 27 + 27 + 27 + 19. A zero trade costs nothing.

| Charge | Futures | Options | Applied on |
|---|---:|---:|---|
| Brokerage | Lower of ₹20 or 0.03% per child order | ₹20 per child order | Both sides |
| NSE exchange | ₹173/crore | ₹3,503/crore | Both sides |
| Investor protection fund | ₹10/crore | ₹50/crore | Both sides |
| SEBI | ₹10/crore | ₹10/crore | Both sides |
| Securities transaction tax | 0.02% | 0.10% | Sales |
| Stamp duty | 0.002% | 0.003% | Purchases |
| GST | 18% | 18% | Brokerage + exchange + investor protection + SEBI |

**Example.** On 4 February the opening hedge bought 55 futures lots at ₹25,752.20. Three orders incurred ₹60 brokerage. Selling 100 calls at ₹176.75 added ₹80 brokerage. Including fees and taxes, opening both legs cost about **₹5,735**.

[Fee implementation](hedging/india.py) · [February exchange charges](https://nsearchives.nseindia.com/content/circulars/FA73061.pdf) · [Brokerage](https://zerodha.com/charges/) · [NSE Clearing](https://www.nseclearing.in/risk-management/equity-derivatives/margins) · [Historical rates and sources](METHODS.md#execution-and-capital)

## Adapting the paper to intraday NIFTY trading

| Constraint | Decision | Consequence |
|---|---|---|
| Two sessions of minute quotes | Reserve 4 and 5 February 2026 for separate replays. Generate all training paths synthetically. | The replays check execution on observed prices. Two days cannot establish reliable historical tail risk. |
| The call expired on 10 February | Trade from 09:16 to 15:30 over 374 intervals. Keep four and three full trading sessions respectively on the option clock at close. | Buy back the option at its observed closing quote. Simulated buybacks use a zero-rate Black mark at 20% volatility, introducing a pricing assumption. |
| Futures trade in whole lots | Hedge 100 short call lots with monthly futures. Charge order-level fees and taxes and test a 0.02 delta band. | Skipping trades saves fees but leaves some exposure between adjustments. |
| Training memory | Score paths in chunks of 1,000. Identify the worst 5% across each full update batch, then recompute only those paths for gradients. | The backward pass keeps far fewer price histories in memory while preserving the batch-wide tail selection. |
| Local training time | Keep 50,000 paths per epoch and run 100 epochs instead of the paper's 5,000 for European calls. | At roughly 14 seconds per epoch, the published budget would take about 20 hours on this setup. I saved both the best validation checkpoint and the last one. |

## Training

The [hedger](hedging/models.py) uses moneyness, analytic delta, remaining time and the previous executed position. The [training loop](nifty.py) optimizes 95% CVaR after [trading costs](hedging/india.py).

The run completed **100 epochs**, covering **5 million generated training paths**, 500 hedger updates and 100 generator updates. Each epoch reused the same 20 validation sets of 10,000 Brownian paths. Epoch **2** minimized validation loss at 21.69 INR per unit. Epoch 100 scored 39.33. The selected pair is stored as hedger.weights.h5 and generator.weights.h5. The epoch100 files contain the final pair.

![Training costs](results/nifty-full/training.png)

The lower panel changes both opponent and paths over time. Only the upper panel compares hedgers on a fixed validation set.

<details>
<summary>Contract, training and execution assumptions</summary>

- **Contract.** NIFTY2621025700CE is treated as the 10 February 2026 weekly call. NIFTY26FEBFUT proxies the underlying. The pricing model ignores basis dynamics, dividends, funding, interest and overnight risk. There is no exercise or expiry settlement in either replay.
- **Clock.** Match 375 one-minute last trades from 09:16 to 15:30 IST by timestamp and convert paise to rupees. At observation i, time in years is (full sessions after today + (374 − i)/375)/252. Synthetic paths split evenly across the two clocks.
- **Prices.** Synthetic paths begin at ₹25,700. A zero-rate Black formula with 20% volatility supplies synthetic option marks and analytic delta. Replays use observed call prices for P&L. Same-minute fills ignore spreads, depth, latency, slippage, stale quotes, partial fills, impact and broker square-off deadlines. Fees exclude contract-note rounding.
- **Training.** Seed 42. Four fresh Gaussian inputs per step, 16 tanh memory units and log increments bounded by 0.05/√375. Two 32-unit tanh layers adjust delta, clipped to [−1, 1]. Forward positions round to whole lots. Gradients pass through rounding using a straight-through estimator. Discrete order counts have zero derivative.
- **Optimization.** Adam at 0.001 for each network. Five disjoint 10,000-path hedger updates followed by one generator update using the same 50,000 innovation sequences. The objective is 95% CVaR of net loss. Validation reuses fixed draws with seed 591. A [separate checkpoint check](results/nifty-full/independent.csv) uses seed 316071, so its estimates differ slightly from the four-model table.
- **Evidence.** One training seed and two previously inspected historical sessions. Neither replay enters gradient updates or checkpoint selection. These results cannot establish consistent profitability.

</details>

## Run the saved models

Python 3.11 recommended. Run from the repository root. The synthetic evaluation uses the included weights and requires no market data.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python validate_submission.py
python compare.py
python bands.py
```

[Method and training guide](METHODS.md) · [Historical data format](data/README.md) · [Training log](results/nifty-full/history.csv) · [Independent results](results/nifty-full/independent.csv)

The historical ledger test skips when private data are absent. For fresh training, work in a separate clone and move the supplied results directory aside first. The published weights are for inference and exclude optimizer state.


To regenerate [daily results](comparison.csv) with licensed quotes, run `python compare.py --data data`. The synthetic comparison needs no private files.


## Why the More Experienced Hedger struggled

Across both unbanded replays the model earned ₹2,52,668 gross, but fees of ₹3,88,840 left a net loss of ₹1,36,172. It traded 1,668 futures lots across 560 orders, compared with ADH’s 474 lots across 259 orders. The band reduced its order count to 137, but it still traded 1,176 lots and lost ₹13,971 after costs.

A plausible explanation is poor transfer from a single frozen training generator and a 50-step simulator with proportional fees to a 374-step grid with integer lots and order-level costs. Even with the band, its 95% CVaR exceeded ADH’s on GBM (₹77.88 versus ₹18.10 per unit) and against the selected ADH generator (₹224.33 versus ₹136.96). The experiment measures the turnover and transfer gap. It cannot isolate the effect of the training generator, time grid or fee model.

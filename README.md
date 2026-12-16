# Adversarial Deep Hedging

**NIFTY options · TensorFlow · 100 epochs · 5 million synthetic paths**

A 0.02 delta band reduced futures orders by **89.2%** and estimated fees by **46.1%** across two intraday replays. The same rule reduced tail risk on Brownian paths but increased it on adversarial paths.

**Research question.** Can an adversarially trained hedge control the worst intraday losses after fees, and what changes if we skip small orders?

## How I got here

### 1. Why did a delta hedge lose money?

I started by selling a European call in a simulator and buying enough of the underlying to offset its Black–Scholes delta. I expected a small hedging error. What surprised me was how much of the loss came from trading. In an early 50-interval experiment, the average net loss was ₹84.92 per unit and average fees were ₹85.01. Even when the price model was right, following every change in delta was expensive.

### 2. Could a recurrent network learn when to trade?

I generated 1,000 price paths with geometric Brownian motion (GBM). That kept the market assumptions familiar while I changed the trading rule. Instead of learning a hedge from scratch, the network learned a correction to Black–Scholes delta. Feeding the previous holding back into the next decision made the policy recurrent. Two traders looking at the same price might reasonably trade different amounts if they already hold different positions.

### 3. Would harder training paths make a better hedger?

I froze a trained market generator, sampled 10,000 paths from it and trained a separate RNN on that fixed dataset. I called it the *More Experienced Hedger*. On the same 10,000 fresh GBM paths, its average loss in the worst 5% of cases was ₹572.87 per unit, compared with ₹209.23 for the smaller GBM-trained RNN. Both the training distribution and the sample count changed, so I couldn't attribute the difference to either alone.

That result changed the question. **What if the market generator could respond to the hedge as it learned?**

These early figures come from a separate 50-interval prototype with a flat 10 bp fee. The code and weights published here cover the intraday experiment below. Its costs and time horizon differ, so the two sets of numbers are not directly comparable.

### 4. From a fixed dataset to an adversarial game

[Hirano, Minami and Imajo (2023), sections 4–6](https://arxiv.org/pdf/2307.13217) gave me a way to formulate that question. At each minute, the generator uses the last price, its memory and fresh noise to produce the next price. The hedger sees only information available when it trades. The generator tries to increase losses in the worst 5% of paths, and the hedger tries to reduce them. I kept the paper's five hedger updates per generator update and its use of Brownian validation paths to select a checkpoint.

## Adapting the paper to NIFTY and a 24 GB Mac

| Constraint | Decision | Consequence |
|---|---|---|
| Two sessions of minute quotes | Reserve 4 and 5 February 2026 for separate replays. Generate all training paths synthetically. | The replays check execution on observed prices. Two days cannot establish reliable historical tail risk. |
| The call expired on 10 February | Trade from 09:16 to 15:30 over 374 intervals. Keep four and three full trading sessions respectively on the option clock at close. | Buy back the option at its observed closing quote. Simulated buybacks use a zero-rate Black mark at 20% volatility, introducing a pricing assumption. |
| Futures trade in whole lots | Hedge 100 short call lots with monthly futures. Charge order-level fees and taxes and test a 0.02 delta band. | Skipping trades saves fees but leaves some exposure between adjustments. |
| 24 GB unified memory | Score paths in chunks of 1,000. Identify the worst 5% across each full update batch, then recompute only those paths for gradients. | The backward pass keeps far fewer price histories in memory while preserving the batch-wide tail selection. |
| Local training time | Keep 50,000 paths per epoch and run 100 epochs instead of the paper's 5,000 for European calls. | At roughly 14 seconds per epoch, the published budget would take about 20 hours on this setup. I saved both the best validation checkpoint and the last one. |

## Training

The [hedger](hedging/models.py) uses moneyness, analytic delta, remaining time and the previous executed position. The [training loop](nifty.py) optimizes 95% CVaR after [trading costs](hedging/india.py).

The run completed **100 epochs**, covering **5 million generated training paths**, 500 hedger updates and 100 generator updates. Each epoch reused the same 20 validation sets of 10,000 Brownian paths. Epoch **2** minimized validation loss at 21.69 INR per unit. Epoch 100 scored 39.33. The selected pair is stored as hedger.weights.h5 and generator.weights.h5. The epoch100 files contain the final pair.

![Training costs](results/nifty-full/training.png)

The lower panel changes both opponent and paths over time. Only the upper panel compares hedgers on a fixed validation set.

## Independent simulation check

10,000 new GBM paths, seed 316071. Loss is the mean of the worst 500 net outcomes with its sign reversed. Lower is better. Values are INR per underlying unit.

| Epoch | Delta band | Mean net P&L | CVaR loss |
|---:|---:|---:|---:|
| 2 | 0.0 | -15.13 | 21.64 |
| 2 | 0.02 | -9.09 | 18.30 |
| 100 | 0.0 | -24.77 | 39.00 |
| 100 | 0.02 | -17.89 | 33.00 |

On 10,000 stress paths from the selected opponent the same selected hedge had a CVaR loss of 125.07 without the band and 136.96 with it. These draws test behavior against a familiar generator. They do not measure historical risk.

## Intraday replays

Each session sells 100 lots of the 25,700 call expiring 10 February 2026 and hedges with monthly futures. Both legs close at the last quote. Figures in INR for the whole position.

| February 2026 | Delta band | Futures orders | Gross P&L | Charges | Net P&L | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|
| 04 | 0 | 118 | 83,128.50 | 56,004.50 | 27,124.00 | 119,854.49 |
| 04 | 0.02 | 14 | 100,074.00 | 31,708.23 | 68,365.77 | 115,235.49 |
| 05 | 0 | 141 | 141,752.00 | 60,045.26 | 81,706.74 | 81,894.80 |
| 05 | 0.02 | 14 | 152,555.00 | 30,849.60 | 121,705.40 | 82,824.50 |

Across both replays the 0.02 execution band reduced futures orders by 89.2% and estimated fees by 46.1%. The rule compares the target with the holding before rounding. Opening and liquidation are mandatory.

## Limits

This is an intraday adaptation. Key differences from the paper are the 100-epoch budget, a 374-interval grid, integer lots, asymmetric charges and a buyback before expiry. Synthetic option marks use a zero-rate Black formula at 20% volatility. Replays use actual option quotes. Fees are estimated. Prices assume immediate fills without market impact. Both historical sessions were excluded from fitting and checkpoint selection but were inspected during development. Two sessions cannot establish profitability. Historical SPAN files are absent, so ELM is only one margin component.

## Run the saved models

Python 3.11 recommended. Run from the repository root. The synthetic evaluation uses the included weights and requires no market data.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python validate_submission.py
python bands.py
```

[Method and training guide](METHODS.md) · [Historical data format](data/README.md) · [Training log](results/nifty-full/history.csv) · [Independent results](results/nifty-full/independent.csv)

The historical ledger test skips when private data are absent. For fresh training, work in a separate clone and move the supplied results directory aside first. The published weights are for inference and exclude optimizer state.

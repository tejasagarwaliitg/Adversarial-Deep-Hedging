# Adversarial Deep Hedging

**NIFTY options · TensorFlow · 100 epochs · 5 million synthetic paths**

A 0.02 delta band reduced futures orders by **89.2%** and estimated fees by **46.1%** across two intraday replays. The same rule reduced tail risk on Brownian paths but increased it on adversarial paths.

**Research question.** Can an adversarially trained hedge control the worst intraday losses after fees, and what changes if we skip small orders?

## Training

I adapted the generator–hedger game of [Hirano et al.](https://arxiv.org/abs/2307.13217) to a short position in 100 NIFTY weekly calls. Each day starts flat and ends flat. A recurrent market generates prices. A separate network learns a correction to analytic delta using moneyness, remaining time and its previous executed position. The two networks take opposite sides of the same 95% CVaR objective.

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

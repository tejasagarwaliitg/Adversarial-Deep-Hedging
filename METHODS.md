# NIFTY intraday adversarial hedging

The current experiment uses only the generator and hedger. Earlier workbook models and the separate normalized paper experiment are archived below. No previous checkpoint initializes this game.

## Two clocks

The short NIFTY2621025700CE is interpreted as the 10 February 2026 weekly ₹25,700 call. Hedge with NIFTY26FEBFUT. The CSV suffix is unreliable. Start each test at 09:16 IST with zero inventory, sell 100 lots and close both legs at 15:30. Each day has 375 observations and 374 returns.

| Test | Calendar days to expiry | Trading sessions after close | Trading years at minute i |
|---|---:|---:|---|
| 4 Feb | 6 | 4 | (4 + (374 − i)/375)/252 |
| 5 Feb | 5 | 3 | (3 + (374 − i)/375)/252 |

This trading clock ignores overnight and weekend variance. The current session is included fractionally. Maturity never reaches zero during either replay.

## Training

Run `python nifty.py` for a small smoke test or `python nifty.py --until 100` for the published budget. New local training saves optimizer state after every full-size epoch. Use `python diagnose.py` to compare saved policies.

## Method and limits

The adversary emits one session of log returns using 16 memory units and four fresh Gaussian inputs at each step. Its tanh increment bound is 0.05 divided by √375, an intraday implementation choice. Synthetic prices start at strike. The 32×32 residual hedge uses moneyness, call delta, previous executed hedge and remaining time. We split paths equally across the two clocks. The game uses five hedger updates per generator update, Adam at 0.001, and 95% CVaR loss in ₹ per unit. We find the worst 5% globally in each update and recompute those paths for gradients. This avoids retaining all activation histories. Checkpoint selection uses 20 fixed 10,000-path Brownian draws at 20% annual volatility. No historical file enters training or selection.

The paper hedges to contractual payoff. Here the option is repurchased before expiry. Synthetic entry and closing marks use a zero-rate Black formula with 20% volatility and the monthly future as proxy. This assumption introduces pricing-model dependence. Realized P&L uses observed call prices exclusively. The two dates have been inspected and replayed previously, so they are held out from fitting but cannot be treated as blind tests. The single-day results do not estimate real-world CVaR.

## Execution and capital

Forward execution rounds to whole lots, with a straight-through gradient for training. Derivatives of discrete order counts are zero. Orders are split at 27 lots (1,800-unit freeze and 65 units per lot). Both legs incur brokerage, exchange and IPFT charges, SEBI fees, GST, sell-side STT and buy-side stamp duty. These are estimates before contract-note rounding, using simultaneous last-traded prices. There are no depth, spread, slippage, margin liquidation or fill-delay simulations. No claim of fillability at the last bar.

In hedging/india.py, minimum_margin returns portfolio initial margin plus ELM plus specified add-ons. Supply contemporaneous portfolio IM from a historical SPAN calculation excluding ELM. The two price files alone cannot determine that number. The replay reports gross ELM only, using the previous NIFTY cash close and current futures price for each inventory. It does not include intermediate child-order peaks. No assumed margin offset, capital constraint or return on margin.

References

- [Hirano et al., §§4–6](https://arxiv.org/pdf/2307.13217)
- [Expiry](https://nsearchives.nseindia.com/content/circulars/FAOP68747.pdf), [holidays](https://nsearchives.nseindia.com/content/circulars/FAOP71777.pdf), [lot size](https://nsearchives.nseindia.com/content/circulars/FAOP70616.pdf), [freeze](https://nsearchives.nseindia.com/content/circulars/FAOP72534.pdf)
- [February exchange charges](https://nsearchives.nseindia.com/content/circulars/FA73061.pdf), [Zerodha](https://zerodha.com/charges/), [pre-April STT](https://nsearchives.nseindia.com/web/mediaattachment/2026-02/Union_Budget_2026-27_20260201_20260228100753.pdf)
- [SEBI upfront collection](https://www.sebi.gov.in/sebi_data/attachdocs/jul-2020/1595245283323.pdf), [NSE Clearing](https://www.nseclearing.in/risk-management/equity-derivatives/margins), [previous closes](https://www.equitypandit.com/share-price/today/nifty-50-historical-data)


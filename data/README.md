# Optional historical replay

Supply licensed CSVs named `20260204_option_minute_prices_non_expiry.csv` and `20260205_option_minute_prices_expiry.csv` in this directory. The second filename retains the vendor label. Both sessions use the 10 February call.

Required columns are date (YYYYMMDD), minute_end (HHMMSS, IST), symbol and last_trade_price (paise). Include one quote per minute from 09:16 through 15:30 for NIFTY26FEBFUT and NIFTY2621025700CE. Run `python replay.py --full` and `python replay.py --full --band 0.02` from the project root. Raw files and individual ledgers are excluded from version control.

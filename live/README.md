# Live executor

Trades one paper book on Hyperliquid. Started for the improved model C (`top5_combined`) on 24 December 2026 in **dry mode**: real prices, real order books, real funding, simulated fills, no key, nothing sent.

- `core.py` rules without network or clock (order sizes, loss limits, sanity checks), tested in `tests/unit/test_live.py`
- `venue.py` the dry account and the real one
- `run.py` one run a minute from cron; `status`, `verify`, `halt`, `flatten`, `resume`

What it does: when the paper book logs a decision (about 10 minutes after each 4-hour close), it moves the account to those weights with immediate-or-cancel orders at most 0.4% from the middle price, closing before opening, and tries again each minute for ten minutes. Changes too small for the exchange's $10 minimum wait until they have grown.

What stops it: -10% in a day or -20% since the start closes everything and switches it off; a decision that looks wrong, changed strategy code or a late decision is not traded; 24 hours without a decision closes everything. `halt` keeps positions and sends nothing more; `flatten` closes all.

Going live: the live folder has its own config (`modelc_live.json`) and does nothing until it is armed. Two steps only the user does, at the user's own keyboard: put an agent wallet's key (it can trade, not withdraw) into the key file, and run `start.sh`, which checks key, account and money and asks for the word START. The very first real order goes out alone, the smallest one; if it does not work three times, the bot switches itself off. `stop.sh` closes everything.

In live mode the bot counts only its own money: `capital` plus the result of its own trades and funding. Deposits, withdrawals and the rest of the account change nothing. The account must have no open positions at the start, and nothing else may trade on it: a fill that is not the bot's own switches it off at once (positions are kept). Unified accounts are supported: their value is the spot USDC balance, which includes open profit.

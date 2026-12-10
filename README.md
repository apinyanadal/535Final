# Paying for Supply: the 30-year auction concession

FINTECH 535 final project, Alex Pina-Nadal & Hanna Boudara. Live site: https://apinyanadal.github.io/535Final/

**Thesis.** Buyers have to be paid to absorb each month's pre-scheduled 30-year bond auction, so the 30-year
Treasury yield rises in the five sessions before it, and a short position in long bonds over those five sessions
collects that payment.

**Part 2.** The rules for every choice in the backtest are in [PROTOCOL.md](PROTOCOL.md) and `config.json`,
committed before the backtest was run. 2010 to 2019 decides; 2020 onward only reports.

## How it runs
Every night at 8:30pm ET `.github/workflows/nightly.yml` runs, in order:

| Step | Writes |
|---|---|
| `tracker.py`: auction calendar, 30-year yield, run-up statistics, wrong-if conditions | `data/tracker.json`, `data/events_30y.csv` |
| `fomc_calendar.py`: scheduled FOMC decision dates from federalreserve.gov | `data/fomc_dates.csv` |
| `research.py`: ETF choice, timing, GO/NO-GO filter, account, live record, next orders | `data/research.json`, `data/blotter.csv`, `data/ledger.csv`, `data/live.json`, `orders/open_orders.json` |

`index.html` reads the JSON files; `pages.yml` redeploys the site after the nightly.

| Data | Source |
|---|---|
| 30-year auction dates, sizes, results | TreasuryDirect, Treasury Fiscal Data |
| Upcoming auction dates | Treasury tentative auction schedule (PDF, quarterly) |
| 30-year, 2-year yield; T-bill rate | FRED `DGS30` (extended with Treasury's daily par yields), `DGS2`, `DTB3` |
| TLT, EDV, ZROZ open, close, dividends | LSEG, Yahoo as fallback. Raw prices stay in the Actions cache, not the repo |
| FOMC dates | Federal Reserve meeting calendars |

If a source fails, the last good copy is used and the failure shows in `logs/latest.json` and the page footer.

## Orders and Sanji
Sanji reads `apinyanadal/535Wheel`, not this repository. `research.py` writes the next window's orders to
`orders/open_orders.json` the night before the window opens (market short at the open, market buy-to-cover at the
open on auction day). `merge_external.py` in 535Wheel copies them into its own `open_orders.json` after checking
each one with the wheel's validator. Orders are only written once the IBKR contract id of the chosen ETF is set in
`config.json` (`instruments.<TICKER>.conid`), and never while a wrong-if condition is triggered.

## Setup
1. Repository secrets: `LSEG_APP_KEY`, `LSEG_USERNAME`, `LSEG_PASSWORD` (same values as 535Wheel).
2. Settings > Pages > Source: GitHub Actions.
3. Actions > Nightly tracker > Run workflow (`run`).

## Local
```
pip install -r requirements.txt
python tracker.py --no-lseg
python research.py --no-lseg    # Yahoo prices instead of LSEG
python -m pytest -q             # offline tests
```

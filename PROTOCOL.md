# Research protocol (frozen 2026-12-10, before any instrument, timing or filter result was computed)

Every rule below was written before running the backtest. Nothing here changes after seeing results.
If a rule turns out to be wrong, the page says so; the rule is not quietly edited.

## Events
Every nominal 30-year Treasury auction (new issues and reopenings) since January 2010, from
`data/auctions_30y.csv`. TIPS excluded. Auction day = D. Sessions are NYSE trading days.

## Periods
- **Design period:** auctions from 2010-01-01 to 2019-12-31. Every choice below is made here only.
- **Test period:** auctions from 2020-01-01 on. Used only to report how the frozen choices performed.

## Base trade
Short at the open of session D-5. Buy to cover at the open of D, before the 1pm auction.

## Profit per trade (per $1 of short notional)
`r = -((P_exit + dividends with ex-date in (entry, exit]) / P_entry - 1) - costs`

The ETF price already contains the income that accrues while the short is open, so no separate carry
charge is added. A dividend that goes ex inside the window is owed by the short and is added back.

| Instrument | Bid/ask, each side | Borrow fee (per year) |
|---|---|---|
| TLT | 0.01% | 0.5% |
| EDV | 0.04% | 1.0% |
| ZROZ | 0.07% | 1.0% |

These are assumptions, set conservatively for the less liquid funds.

## Choice 1: instrument
Among TLT, EDV and ZROZ, with the base trade, pick the highest **design-period net Sharpe**
(mean / standard deviation of per-trade net return, times sqrt(12)). Ties go to TLT.

## Choice 2: timing
On the chosen instrument, test entry at the open of D-7, D-5 or D-3 and exit at the open of D or D+1.
Keep the base trade (D-5 to D) unless another pair beats it by at least 0.10 in design-period net Sharpe.

## Choice 3: GO/NO-GO filter (walk-forward, no look-ahead)
- Label: 1 if the trade's net return is above zero.
- Features, all known on the night before entry:
  1. `trend`: change in the 30-year yield over the prior 20 sessions (bp)
  2. `fed`: change in the 2-year yield over the prior 60 sessions (bp), the market's read of the Fed's direction
  3. `vol`: standard deviation of daily 30-year yield changes over the prior 20 sessions (bp)
  4. `fomc`: 1 if an FOMC decision day falls on a session the short is held through (published a year ahead)
  5. `reopen`: 1 for a reopening, 0 for a new issue (on Treasury's tentative schedule)
- Model: logistic regression, L2 penalty, C = 1.0. Features standardized with the training set's mean and standard deviation only.
- Walk-forward: each trade is scored by a model trained only on trades that had **already exited before its entry**.
  At least 36 training trades are required; before that the trade is taken.
- GO if the predicted probability is at least 0.5.
- Simple rule tested alongside: skip any window that contains an FOMC decision.
- The filter (or the simple rule) is used live only if its design-period net Sharpe beats the unfiltered trade.
  If both beat it, the one with the higher design-period net Sharpe is used. Skipped windows count as zero
  return, so every version is measured on the same calendar of auctions.
  Its test-period result is reported whatever it is.

## Backtest account
$100,000 equity. Short notional equal to equity during each window. Equity earns the 3-month T-bill rate
(FRED DTB3) every day. Borrow fee charged on the short notional. Benchmarks: cash (T-bills) and buy-and-hold TLT
with dividends.

## Live
Thesis published 2026-11-24. Every window after that date is recorded as a live trade with the same rules.
Orders are written nightly in Sanji's format. No new entry while any wrong-if condition is triggered.

## Data
LSEG daily open, close and dividends (primary). Yahoo daily chart data as the fallback if LSEG fails,
as in the course reference example. FRED for yields and T-bills. Treasury for auctions. The Federal
Reserve for FOMC dates. The source used is reported on the page.

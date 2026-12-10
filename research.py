"""
Part 2: the backtest, the frozen choices, the walk-forward GO/NO-GO filter, and the live layer.

Every rule comes from PROTOCOL.md and config.json, both committed before this file was first run.

Writes (all derived, safe to publish):
  data/research.json        everything the page shows
  data/blotter.csv          every trade of the final strategy, taken or skipped
  data/ledger.csv           daily account of the final strategy
  data/live.json            live record since the thesis went public, and the next planned trade
  orders/open_orders.json   Sanji orders for the next window (only when the instrument's conid is set)

Raw prices stay in data/px_*.csv and data/div_*.csv, which are kept in the Actions cache, not in git.

Run:  python research.py              LSEG first, Yahoo fallback
      python research.py --no-lseg    Yahoo only (local runs)
"""
import argparse
import io
import json
import math
import os
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import tracker as T

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
INSTR = CFG["instruments"]
START = pd.Timestamp(CFG["start"])
DESIGN_END = pd.Timestamp(CFG["design_end"])
INCEPTION = pd.Timestamp(CFG["inception"])
PERIODS = {"design": (START, DESIGN_END), "test": (DESIGN_END + pd.Timedelta(days=1), pd.Timestamp("2100-01-01"))}
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"


class StopRun(Exception):
    pass


def ann_sharpe(r, per_year=12):
    r = pd.Series(r, dtype=float).dropna()
    if len(r) < 3 or r.std() == 0:
        return None
    return float(r.mean() / r.std() * math.sqrt(per_year))


def t_stat(r):
    r = pd.Series(r, dtype=float).dropna()
    if len(r) < 3 or r.std() == 0:
        return None
    return float(r.mean() / (r.std() / math.sqrt(len(r))))


def in_period(dates, name):
    a, b = PERIODS[name]
    d = pd.to_datetime(dates)
    return (d >= a) & (d <= b)


# ================================================================ data: prices and dividends
def lseg_history(ld, ric, start, end):
    """Daily open/close, two-year chunks, each checked for silent truncation (course LSEG guidelines)."""
    frames, a, end = [], pd.Timestamp(start), pd.Timestamp(end)
    while a <= end:
        b = min(a + pd.DateOffset(years=2), end)
        try:
            df = ld.get_history(universe=ric, fields=["OPEN_PRC", "TRDPRC_1"], interval="daily",
                                start=a.date().isoformat(), end=(b + pd.Timedelta(days=1)).date().isoformat())
            chunk = T.parse_tlt_frame(df)
        except Exception:
            if any(len(f) for f in frames):
                raise
            chunk = pd.DataFrame()                 # before the fund existed LSEG returns an error
        started = any(len(f) for f in frames)
        # A capped request drops the oldest rows, so a late first date means truncation. The one exception is
        # the chunk where the fund starts trading (ZROZ launched in October 2009): nothing has been kept yet.
        if (b - a).days > 20 and started and (chunk.empty or chunk.index.min() > a + pd.Timedelta(days=10)):
            raise StopRun(f"LSEG history for {ric} looks truncated from {a.date()}")
        frames.append(chunk)
        a = b + pd.Timedelta(days=1)
        time.sleep(0.4)
    frames = [f for f in frames if len(f)]
    if not frames:
        return pd.DataFrame(columns=["open", "close"])
    out = pd.concat(frames).astype(float)
    return out[~out.index.duplicated(keep="last")].sort_index()


def lseg_dividends(ld, ric):
    df = ld.get_data(universe=[ric], fields=["TR.DivExDate", "TR.DivUnadjustedGross"],
                     parameters={"SDate": "2009-01-01", "EDate": date.today().isoformat()})
    if df is None or len(df) == 0:
        raise StopRun(f"LSEG returned no dividends for {ric}")
    c_date = next((c for c in df.columns if "ex" in str(c).lower() and "date" in str(c).lower()), None)
    c_amt = next((c for c in df.columns if c != c_date and str(c).lower() not in ("instrument",)
                  and pd.to_numeric(df[c], errors="coerce").notna().any()), None)
    if c_date is None or c_amt is None:
        raise StopRun(f"LSEG dividend columns not recognised: {list(df.columns)}")
    out = pd.DataFrame({"ex_date": pd.to_datetime(df[c_date], errors="coerce"),
                        "amount": pd.to_numeric(df[c_amt], errors="coerce")}).dropna()
    out = out[out["amount"] > 0]
    if len(out) < 10:
        raise StopRun(f"LSEG returned only {len(out)} dividends for {ric}")
    out["ex_date"] = out["ex_date"].dt.tz_localize(None).dt.normalize()
    return out.drop_duplicates("ex_date").sort_values("ex_date").reset_index(drop=True)


def yahoo(sym, start="2009-06-01"):
    """Public fallback, as in the course reference example: unadjusted daily open/close and dividends."""
    p1 = int(pd.Timestamp(start).timestamp())
    p2 = int(time.time()) + 86400
    js = T.http_get(YAHOO.format(sym=sym), params={"period1": p1, "period2": p2, "interval": "1d",
                                                   "events": "div", "includeAdjustedClose": "false"}).json()
    res = js["chart"]["result"][0]
    tz = res["meta"].get("exchangeTimezoneName", "America/New_York")
    idx = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
    q = res["indicators"]["quote"][0]
    px = pd.DataFrame({"open": q["open"], "close": q["close"]}, index=idx).astype(float).dropna()
    px = px[~px.index.duplicated(keep="last")].sort_index()
    divs = res.get("events", {}).get("dividends", {})
    dv = pd.DataFrame([{"ex_date": pd.to_datetime(v["date"], unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize(),
                        "amount": float(v["amount"])} for v in divs.values()])
    if dv.empty:
        dv = pd.DataFrame(columns=["ex_date", "amount"])
    return px, dv.sort_values("ex_date").reset_index(drop=True)


def load_instruments(status, use_lseg=True):
    """Prices and dividends per instrument: LSEG, then Yahoo, then the cache. Source reported per instrument."""
    out = {}
    ld = session = None
    if use_lseg:
        try:
            ld, session = T.open_lseg_session()
        except Exception as e:
            status["lseg_session"] = f"failed: {e}"
            ld = None
    try:
        for tk, ic in INSTR.items():
            px_path, dv_path = DATA / f"px_{tk}.csv", DATA / f"div_{tk}.csv"
            src_path = DATA / f"px_{tk}_source.csv"           # which source the cached prices came from
            old_px = pd.read_csv(px_path, index_col=0, parse_dates=True) if px_path.exists() else pd.DataFrame()
            old_src = src_path.read_text(encoding="utf-8").strip() if src_path.exists() else ""
            old_dv = pd.read_csv(dv_path, parse_dates=["ex_date"]) if dv_path.exists() else pd.DataFrame()
            px = dv = None
            src = {"prices": None, "dividends": None}
            if ld is not None:
                for ric in ic["rics"]:
                    try:
                        # Top up the cache only if it came from this same LSEG code; otherwise download it all,
                        # so prices from two sources are never spliced together.
                        top_up = len(old_px) and old_src == f"LSEG {ric}"
                        start = (old_px.index.max() - pd.Timedelta(days=14)) if top_up else pd.Timestamp("2009-06-01")
                        new = lseg_history(ld, ric, start, pd.Timestamp(date.today()))
                        if new.empty or new["open"].notna().mean() < 0.9:
                            raise StopRun(f"{ric}: no usable opens")
                        px = pd.concat([f for f in ((old_px if top_up else None), new) if f is not None and len(f)]).astype(float)
                        px = px[~px.index.duplicated(keep="last")].sort_index()
                        src["prices"] = f"LSEG {ric}"
                        try:
                            dv = lseg_dividends(ld, ric)
                            src["dividends"] = f"LSEG {ric}"
                        except Exception as e:
                            src["dividends_error"] = str(e)[:120]
                        break
                    except Exception as e:
                        src.setdefault("lseg_errors", []).append(f"{ric}: {str(e)[:100]}")
            if px is None or dv is None:
                try:
                    ypx, ydv = yahoo(ic["yahoo"])
                    if px is None:
                        px, src["prices"] = ypx, "Yahoo"
                    if dv is None:
                        dv, src["dividends"] = ydv, "Yahoo"
                except Exception as e:
                    src["yahoo_error"] = str(e)[:120]
            if px is None and len(old_px):
                px, src["prices"] = old_px.astype(float), "cache"
            if dv is None and len(old_dv):
                dv, src["dividends"] = old_dv, "cache"
            status[tk] = src
            if px is None or dv is None or len(px) < 2500:
                status[tk]["excluded"] = "not enough data"
                continue
            px.index.name = "date"
            px["open"] = px["open"].fillna(px["close"].shift(1))   # a missing open is rare; use the prior close
            px = px.dropna()
            px.to_csv(px_path)
            src_path.write_text(str(src["prices"]) + "\n", encoding="utf-8")
            dv.to_csv(dv_path, index=False)
            out[tk] = {"px": px, "div": dv}
    finally:
        if session is not None:
            try:
                session.close()
            except Exception:
                pass
    if "TLT" not in out:
        raise StopRun("TLT prices unavailable from every source")
    return out


def fred_series(sid, status):
    path = DATA / f"fred_{sid}.csv"
    try:
        df = pd.read_csv(io.StringIO(T.http_get(FRED.format(sid=sid)).text))
        s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(df.iloc[:, 0])).dropna()
        s.rename(sid).rename_axis("date").to_csv(path)
        status[f"fred_{sid}"] = "ok"
        return s
    except Exception as e:
        status[f"fred_{sid}"] = f"failed: {e.__class__.__name__}"
        if path.exists():
            return pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        raise StopRun(f"FRED {sid} unavailable and no cache")


# ================================================================ trades
def features_at(y30, y2, night):
    """Everything known at the close of `night`, the session before entry."""
    a = y30[y30.index <= night]
    b = y2[y2.index <= night]
    if len(a) < 25 or len(b) < 65:
        return None
    d = a.diff().iloc[-20:] * 100
    return {"trend": float((a.iloc[-1] - a.iloc[-21]) * 100),
            "fed": float((b.iloc[-1] - b.iloc[-61]) * 100),
            "vol": float(d.std())}


def build_trades(tk, data, auctions, fomc, y30, y2, entry_off, exit_off, include_future_entry=False):
    px, dv = data[tk]["px"], data[tk]["div"]
    ic = INSTR[tk]
    idx = px.index
    rows = []
    for _, a in auctions.iterrows():
        D = a["date"]
        if D < START or D not in idx:
            continue
        j = idx.get_loc(D)
        je, jx = j - entry_off, j + exit_off
        if je < 1:
            continue
        entry = idx[je]
        night = idx[je - 1]
        f = features_at(y30, y2, night)
        if f is None:
            continue
        exit_known = jx < len(idx)
        exit_d = idx[jx] if exit_known else None
        p0 = px["open"].iloc[je]
        p1 = px["open"].iloc[jx] if exit_known else None
        hold_end = exit_d if exit_known else pd.Timestamp("2100-01-01")
        div = float(dv.loc[(dv["ex_date"] > entry) & (dv["ex_date"] <= hold_end), "amount"].sum()) if exit_known else 0.0
        fomc_in = bool(((fomc >= entry) & (fomc < hold_end)).any()) if exit_known else \
            bool(((fomc >= entry) & (fomc < D + pd.Timedelta(days=exit_off * 2 + 1))).any())
        days = (exit_d - entry).days if exit_known else None
        cost = 2 * ic["side_cost_pct"] + (ic["borrow_pct"] * days / 365 if days else 0)
        gross = -((p1 + div) / p0 - 1) * 100 if exit_known else None
        rows.append({
            "auction": D, "reopening": bool(a["reopening"]), "size_bn": a.get("offering_bn"),
            "entry": entry, "exit": exit_d, "night": night, "p_entry": p0, "p_exit": p1, "div": div,
            "gross_pct": gross, "cost_pct": cost, "net_pct": None if gross is None else gross - cost,
            "fomc": int(fomc_in), "reopen": int(bool(a["reopening"])), **f,
        })
    t = pd.DataFrame(rows)
    if not include_future_entry:
        t = t[t["exit"].notna()]
    return t.reset_index(drop=True)


def period_stats(t, col="net_pct"):
    out = {}
    for name in PERIODS:
        s = t.loc[in_period(t["auction"], name), col].astype(float)
        out[name] = {"n": int(s.notna().sum()), "mean_pct": T.r1(s.mean(), 3), "sd_pct": T.r1(s.std(), 3),
                     "hit_rate": T.r1((s > 0).mean() * 100, 0), "t_stat": T.r1(t_stat(s), 2),
                     "sharpe": T.r1(ann_sharpe(s), 2), "sum_pct": T.r1(s.sum(), 2)}
    return out


# ================================================================ walk-forward filter
def walk_forward(t, feats, C, min_train, threshold):
    """Score each trade with a model fit only on trades that exited before it was entered."""
    from sklearn.linear_model import LogisticRegression
    t = t.sort_values("entry").reset_index(drop=True)
    probs, ntrain, coefs = [], [], []
    y_all = (t["net_pct"] > 0).astype(int)
    for i, row in t.iterrows():
        tr = t[t["exit"] < row["entry"]]
        if len(tr) < min_train or tr["net_pct"].isna().all():
            probs.append(None); ntrain.append(len(tr)); coefs.append(None)
            continue
        ytr = (tr["net_pct"] > 0).astype(int)
        if ytr.nunique() < 2:
            probs.append(float(ytr.iloc[0])); ntrain.append(len(tr)); coefs.append(None)
            continue
        X = tr[feats].astype(float)
        mu, sd = X.mean(), X.std().replace(0, 1.0)
        m = LogisticRegression(C=C, max_iter=2000).fit(((X - mu) / sd).values, ytr.values)
        x = ((row[feats].astype(float) - mu) / sd).values.reshape(1, -1)
        probs.append(float(m.predict_proba(x)[0, 1])); ntrain.append(len(tr))
        coefs.append(dict(zip(feats, m.coef_[0].tolist())))
    t["p_good"] = probs
    t["n_train"] = ntrain
    t["coefs"] = coefs
    t["go_logit"] = [True if p is None else p >= threshold for p in probs]
    t["go_fomc"] = t["fomc"] == 0
    t["good"] = y_all
    return t


def final_model(t, feats, C):
    """Model trained on every completed trade: the one used for the next live decision."""
    from sklearn.linear_model import LogisticRegression
    X = t[feats].astype(float)
    mu, sd = X.mean(), X.std().replace(0, 1.0)
    y = (t["net_pct"] > 0).astype(int)
    m = LogisticRegression(C=C, max_iter=2000).fit(((X - mu) / sd).values, y.values)
    return m, mu, sd


def confusion(sub, go_col):
    s = sub[sub["p_good"].notna()]
    if s.empty:
        return None
    go, good = s[go_col].astype(bool), s["good"].astype(bool)
    tp, fp = int((go & good).sum()), int((go & ~good).sum())
    fn, tn = int((~go & good).sum()), int((~go & ~good).sum())
    n = tp + fp + fn + tn
    return {"n": n, "go_good": tp, "go_bad": fp, "skip_good": fn, "skip_bad": tn,
            "accuracy": T.r1(100 * (tp + tn) / n, 0) if n else None,
            "precision": T.r1(100 * tp / (tp + fp), 0) if tp + fp else None,
            "base_rate": T.r1(100 * good.mean(), 0)}


# ================================================================ daily account
def simulate(px, dv, trades, dtb3, equity0, side_cost, borrow_pct, take=None):
    """Daily account: equity earns T-bills; during each taken window it is short its own value in the ETF."""
    idx = px.index[px.index >= START - pd.Timedelta(days=10)]
    rf = dtb3.reindex(idx, method="ffill").fillna(0) / 100.0
    entries = {}
    for k, r in trades.iterrows():
        if take is None or bool(take.iloc[k]):
            entries[r["entry"]] = r["exit"]
    divmap = dv.groupby("ex_date")["amount"].sum()
    E, shares, exit_at, prev_close, prev_day = equity0, 0.0, None, None, None
    rows = []
    for d in idx:
        o, c = px.at[d, "open"], px.at[d, "close"]
        if prev_day is not None:
            gap = (d - prev_day).days
            E += E * rf.get(prev_day, 0.0) * gap / 360.0           # T-bill interest on equity
            if shares:
                E += shares * (o - prev_close)                       # overnight move (shares < 0)
                E -= abs(shares) * prev_close * borrow_pct / 100 * gap / 365
                if d in divmap.index:
                    E -= abs(shares) * divmap[d]                     # the short owes the dividend
        if shares and exit_at == d:
            E -= abs(shares) * o * side_cost / 100
            shares, exit_at = 0.0, None
        if not shares and d in entries:
            shares = -E / o
            exit_at = entries[d]
            E -= abs(shares) * o * side_cost / 100
        if shares:
            E += shares * (c - o)
        rows.append((d, E, shares, c))
        prev_close, prev_day = c, d
    led = pd.DataFrame(rows, columns=["date", "equity", "shares", "close"]).set_index("date")
    return led[led.index >= START]


def total_return_index(px, dv):
    c = px["close"]
    divmap = dv.groupby("ex_date")["amount"].sum().reindex(c.index).fillna(0)
    r = (c + divmap) / c.shift(1) - 1
    return (1 + r.fillna(0)).cumprod()


def nav_metrics(eq, rf_daily):
    eq = eq.dropna()
    if len(eq) < 30:
        return None
    r = eq.pct_change().dropna()
    ex = r - rf_daily.reindex(r.index).fillna(0)
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    dd = (eq / eq.cummax() - 1).min()
    return {"total_pct": T.r1((eq.iloc[-1] / eq.iloc[0] - 1) * 100, 1),
            "gmrr_pct": T.r1(((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1) * 100, 2) if years > 0 else None,
            "vol_pct": T.r1(r.std() * math.sqrt(252) * 100, 2),
            "sharpe": T.r1(ex.mean() / ex.std() * math.sqrt(252), 2) if r.std() * math.sqrt(252) > 0.005 else None,
            "max_dd_pct": T.r1(dd * 100, 1)}


# ================================================================ live
def nyse_sessions(a, b):
    import exchange_calendars as xc
    return xc.get_calendar("XNYS").sessions_in_range(a, b).tz_localize(None)


def next_window(tracker_json, entry_off, exit_off):
    nx = tracker_json.get("next_auction")
    if not nx:
        return None
    D = pd.Timestamp(nx["date"])
    s = nyse_sessions(D - pd.Timedelta(days=30), D + pd.Timedelta(days=15))
    if D not in s:
        return None
    j = s.get_loc(D)
    return {"auction": D, "entry": s[j - entry_off], "exit": s[j + exit_off], "night": s[j - entry_off - 1],
            "reopening": bool(nx.get("reopening")), "status": nx.get("status")}


def sanji_order(oid, for_day, action, qty, conid):
    return {"id": oid, "for": for_day.strftime("%Y-%m-%d"), "order_type": "mkt", "action": action,
            "qty": int(qty), "underlying": int(conid), "contract": "underlying", "ref": "open"}


# ================================================================ main
def run(use_lseg=True, now=None):
    now = now or datetime.now(timezone.utc)
    status = {}
    data = load_instruments(status, use_lseg)
    auctions = pd.read_csv(DATA / "auctions_30y.csv", parse_dates=["date"])
    trk = json.loads((DATA / "tracker.json").read_text(encoding="utf-8"))
    nx = trk.get("next_auction")
    if nx and pd.Timestamp(nx["date"]) not in set(auctions["date"]):
        # A scheduled auction not yet in Treasury's results feed still has a window that can be measured
        auctions = pd.concat([auctions, pd.DataFrame([{"date": pd.Timestamp(nx["date"]),
                                                       "reopening": bool(nx.get("reopening")),
                                                       "offering_bn": nx.get("offering_bn")}])], ignore_index=True)
    fomc = pd.to_datetime(pd.read_csv(DATA / "fomc_dates.csv")["decision_day"])
    y30 = pd.read_csv(DATA / "dgs30.csv", index_col=0, parse_dates=True).iloc[:, 0]
    y2 = fred_series("DGS2", status)
    dtb3 = fred_series("DTB3", status)
    feats = CFG["features"]

    # ---- Choice 1: instrument, base timing, design period only
    choice1 = {}
    base = {}
    for tk in data:
        t = build_trades(tk, data, auctions, fomc, y30, y2, CFG["base_entry"], CFG["base_exit"])
        base[tk] = t
        choice1[tk] = period_stats(t)
    cands = {tk: (v["design"]["sharpe"] if v["design"]["sharpe"] is not None else -9) for tk, v in choice1.items()}
    best = max(cands.values())
    chosen = "TLT" if cands.get("TLT") == best else max(cands, key=cands.get)

    # ---- Choice 2: timing on the chosen instrument, design period only
    grid = []
    for e in CFG["entry_grid"]:
        for x in CFG["exit_grid"]:
            t = build_trades(chosen, data, auctions, fomc, y30, y2, e, x)
            st = period_stats(t)
            grid.append({"entry": e, "exit": x, "design": st["design"], "test": st["test"]})
    base_s = next(g for g in grid if g["entry"] == CFG["base_entry"] and g["exit"] == CFG["base_exit"])["design"]["sharpe"] or -9
    best_g = max(grid, key=lambda g: g["design"]["sharpe"] if g["design"]["sharpe"] is not None else -9)
    if (best_g["design"]["sharpe"] or -9) >= base_s + CFG["sharpe_margin"]:
        entry_off, exit_off = best_g["entry"], best_g["exit"]
    else:
        entry_off, exit_off = CFG["base_entry"], CFG["base_exit"]

    # ---- Choice 3: walk-forward filter on the chosen trade
    t = build_trades(chosen, data, auctions, fomc, y30, y2, entry_off, exit_off)
    t = walk_forward(t, feats, CFG["C"], CFG["min_train"], CFG["threshold"])
    t["r_none"] = t["net_pct"]
    t["r_logit"] = np.where(t["go_logit"], t["net_pct"], 0.0)
    t["r_fomc"] = np.where(t["go_fomc"], t["net_pct"], 0.0)
    versions = {}
    for v in ("none", "logit", "fomc"):
        versions[v] = period_stats(t, f"r_{v}")
    ds = {v: versions[v]["design"]["sharpe"] if versions[v]["design"]["sharpe"] is not None else -9 for v in versions}
    beats = {v: s for v, s in ds.items() if v != "none" and s > ds["none"]}
    filt = max(beats, key=beats.get) if beats else "none"
    take = t["go_logit"] if filt == "logit" else t["go_fomc"] if filt == "fomc" else pd.Series(True, index=t.index)
    t["taken"] = take.astype(bool)
    t["r_final"] = np.where(t["taken"], t["net_pct"], 0.0)

    diag = {}
    for name in PERIODS:
        sub = t[in_period(t["auction"], name)]
        diag[name] = {"logit": confusion(sub, "go_logit"), "fomc": confusion(sub, "go_fomc")}
    wf = pd.DataFrame([c for c in t.loc[in_period(t["auction"], "test"), "coefs"] if c])
    importance = []
    for f in feats:
        if not wf.empty:
            col = wf[f]
            importance.append({"feature": f, "mean_coef": T.r1(col.mean(), 3),
                               "same_sign_pct": T.r1(100 * (np.sign(col) == np.sign(col.mean())).mean(), 0)})
    fm, mu, sd = final_model(t, feats, CFG["C"])
    final_coefs = {f: T.r1(c, 3) for f, c in zip(feats, fm.coef_[0])}

    # ---- Daily accounts
    ic = INSTR[chosen]
    px, dv = data[chosen]["px"], data[chosen]["div"]
    led = simulate(px, dv, t, dtb3, CFG["equity"], ic["side_cost_pct"], ic["borrow_pct"], take=t["taken"])
    led_raw = simulate(px, dv, t, dtb3, CFG["equity"], ic["side_cost_pct"], ic["borrow_pct"], take=None)
    tb = base["TLT"]
    led_tlt = simulate(data["TLT"]["px"], data["TLT"]["div"], tb, dtb3, CFG["equity"],
                       INSTR["TLT"]["side_cost_pct"], INSTR["TLT"]["borrow_pct"])
    rf = (dtb3 / 100 / 360).reindex(led.index, method="ffill").fillna(0)
    days_gap = pd.Series(led.index, index=led.index).diff().dt.days.fillna(1)
    rf_daily = rf.shift(1).fillna(0) * days_gap
    cash = CFG["equity"] * (1 + rf_daily).cumprod()
    tri = total_return_index(data["TLT"]["px"], data["TLT"]["div"]).reindex(led.index).ffill()
    hold = CFG["equity"] * tri / tri.iloc[0]
    accounts = {"strategy": led["equity"], "unfiltered": led_raw["equity"], "base_tlt": led_tlt["equity"].reindex(led.index).ffill(),
                "cash": cash, "hold_tlt": hold}
    metrics = {}
    for name, (a, b) in {**PERIODS, "full": (START, pd.Timestamp("2100-01-01"))}.items():
        metrics[name] = {k: nav_metrics(v[(v.index >= a) & (v.index <= b)], rf_daily) for k, v in accounts.items()}
    beta = None
    sr, hr = led["equity"].pct_change(), hold.pct_change()
    both = pd.concat([sr, hr], axis=1).dropna()
    if len(both) > 100:
        beta = T.r1(float(np.cov(both.iloc[:, 0], both.iloc[:, 1])[0, 1] / both.iloc[:, 1].var()), 3)

    # ---- Where the per-trade return comes from (chosen instrument, chosen timing, every window)
    def breakdown(rows):
        if not len(rows):
            return None
        price = -(rows["p_exit"] / rows["p_entry"] - 1) * 100
        divd = -(rows["div"] / rows["p_entry"]) * 100
        side = 2 * ic["side_cost_pct"]
        return {"n": int(len(rows)), "price_pct": T.r1(price.mean(), 3), "div_pct": T.r1(divd.mean(), 3),
                "spread_pct": T.r1(-side, 3), "borrow_pct": T.r1(-(rows["cost_pct"].mean() - side), 3),
                "net_pct": T.r1(rows["net_pct"].mean(), 3), "sd_pct": T.r1(rows["net_pct"].std(), 3)}
    done = t[t["net_pct"].notna()]
    alpha = {k: breakdown(done[in_period(done["auction"], k)]) for k in PERIODS}
    alpha["full"] = breakdown(done)
    ret = px["close"].pct_change() * 100
    dy = (y30.diff() * 100).reindex(ret.index)
    xy = pd.concat([ret, dy], axis=1).dropna().iloc[-504:]
    alpha["move_per_bp_pct"] = T.r1(float(np.polyfit(xy.iloc[:, 1], xy.iloc[:, 0], 1)[0]), 3) if len(xy) > 100 else None

    # ---- Live record and the next window
    kill = [w["id"] for w in trk.get("wrong_if", []) if w.get("triggered")]
    live_rows = t[t["entry"] > INCEPTION]
    live = {"inception": INCEPTION.strftime("%Y-%m-%d"), "instrument": chosen,
            "trades": [{"auction": r["auction"].strftime("%Y-%m-%d"), "entry": r["entry"].strftime("%Y-%m-%d"),
                        "exit": r["exit"].strftime("%Y-%m-%d"), "p_entry": T.r1(r["p_entry"], 2),
                        "p_exit": T.r1(r["p_exit"], 2), "net_pct": T.r1(r["net_pct"], 3),
                        "fomc": bool(r["fomc"]), "p_good": T.r1(r["p_good"], 3), "taken": bool(r["taken"]),
                        "pnl_usd": T.r1(CFG["equity"] * r["net_pct"] / 100, 0) if r["taken"] else 0.0}
                       for _, r in live_rows.iterrows()],
            "kill_switch": kill}
    nw = next_window(trk, entry_off, exit_off)
    orders, order_note = [], ""
    if nw:
        last_px_day = px.index.max()
        f = features_at(y30, y2, min(nw["night"], y30.index.max()))
        fomc_in = bool(((fomc >= nw["entry"]) & (fomc < nw["exit"])).any())
        x = pd.Series({**(f or {}), "fomc": int(fomc_in), "reopen": int(nw["reopening"])})
        p = float(fm.predict_proba((((x[feats].astype(float) - mu) / sd).values).reshape(1, -1))[0, 1]) if f else None
        go = (p is None or p >= CFG["threshold"]) if filt == "logit" else (not fomc_in) if filt == "fomc" else True
        features_final = nw["night"] <= y30.index.max()
        qty = int(CFG["equity"] // px["close"].iloc[-1])
        live["next"] = {"auction": nw["auction"].strftime("%Y-%m-%d"), "entry": nw["entry"].strftime("%Y-%m-%d"),
                        "exit": nw["exit"].strftime("%Y-%m-%d"), "schedule": nw["status"], "fomc": fomc_in,
                        "p_good": T.r1(p, 3), "go": bool(go and not kill), "features_final": bool(features_final),
                        "qty": qty, "filter": filt}
        conid = ic.get("conid")
        today_et = pd.Timestamp(now.astimezone(timezone.utc)).tz_localize(None) - pd.Timedelta(hours=5)
        nxt_sessions = nyse_sessions(today_et.normalize() + pd.Timedelta(days=1), today_et.normalize() + pd.Timedelta(days=10))
        tomorrow = nxt_sessions[0] if len(nxt_sessions) else None
        if conid is None:
            order_note = f"no orders written: set the IBKR conid for {chosen} in config.json"
        elif tomorrow is not None and tomorrow == nw["entry"] and features_final:
            if live["next"]["go"]:
                orders.append(sanji_order(f"auction-{nw['auction']:%Y-%m-%d}-short", nw["entry"], "SHT", qty, conid))
                orders.append(sanji_order(f"auction-{nw['auction']:%Y-%m-%d}-cover", nw["exit"], "BTC", qty, conid))
                order_note = "entry and cover orders written for this window"
            else:
                order_note = "window skipped: " + ("a wrong-if condition is triggered" if kill else "the filter says NO-GO")
        else:
            order_note = "no order tonight; orders are written the night before the window opens"
    live["order_note"] = order_note
    odir = ROOT / "orders"
    odir.mkdir(exist_ok=True)
    opath = odir / "open_orders.json"
    old = json.loads(opath.read_text(encoding="utf-8")) if opath.exists() else []
    ids = {o["id"] for o in orders}
    merged = sorted([o for o in old if o["id"] not in ids] + orders, key=lambda o: (o["for"], o["id"]))
    opath.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")

    # ---- Outputs
    blot = t[["auction", "reopening", "entry", "exit", "p_entry", "p_exit", "div", "gross_pct", "cost_pct", "net_pct",
              "trend", "fed", "vol", "fomc", "p_good", "n_train", "go_logit", "go_fomc", "taken"]].copy()
    blot.insert(0, "instrument", chosen)
    blot["period"] = np.where(in_period(blot["auction"], "design"), "design", "test")
    blot["shares_per_100k"] = (CFG["equity"] / blot["p_entry"]).round(1)
    for c in ("p_entry", "p_exit", "div"):
        blot[c] = blot[c].round(4)
    for c in ("gross_pct", "cost_pct", "net_pct", "trend", "fed", "vol", "p_good"):
        blot[c] = blot[c].astype(float).round(4)
    blot.to_csv(DATA / "blotter.csv", index=False, date_format="%Y-%m-%d")
    ledger = pd.DataFrame({"equity": led["equity"].round(2), "short_shares": (-led["shares"]).round(2),
                           "in_trade": (led["shares"] != 0).astype(int)})
    ledger.to_csv(DATA / "ledger.csv", date_format="%Y-%m-%d")

    def series(s, step=1):
        s = s.dropna()
        return {"dates": [d.strftime("%Y-%m-%d") for d in s.index[::step]], "v": [T.r1(v, 1) for v in s.values[::step]]}

    out = {
        "generated_at": now.strftime("%Y-%m-%d %H:%M UTC"),
        "sources": status,
        "protocol": {k: CFG[k] for k in ("start", "design_end", "base_entry", "base_exit", "entry_grid", "exit_grid",
                                         "sharpe_margin", "min_train", "threshold", "C", "features")},
        "costs": {tk: {"side_cost_pct": INSTR[tk]["side_cost_pct"], "borrow_pct": INSTR[tk]["borrow_pct"]} for tk in INSTR},
        "choice1": {"stats": choice1, "chosen": chosen},
        "choice2": {"grid": grid, "chosen": {"entry": entry_off, "exit": exit_off}, "base_design_sharpe": T.r1(base_s, 2)},
        "choice3": {"versions": versions, "chosen": filt, "diagnostics": diag, "wf_importance": importance,
                    "final_coefs": final_coefs, "n_trades": int(len(t))},
        "final": {"instrument": chosen, "entry": entry_off, "exit": exit_off, "filter": filt,
                  "stats": period_stats(t, "r_final"), "taken": int(t["taken"].sum()), "skipped": int((~t["taken"]).sum())},
        "metrics": metrics, "beta_to_tlt": beta, "alpha": alpha,
        "nav": {k: series(v, 5) for k, v in accounts.items()},
        "per_trade": [{"auction": r["auction"].strftime("%Y-%m-%d"), "net": T.r1(r["net_pct"], 3),
                       "taken": bool(r["taken"]), "p": T.r1(r["p_good"], 3), "fomc": int(r["fomc"]),
                       "go_logit": bool(r["go_logit"]), "go_fomc": bool(r["go_fomc"])} for _, r in t.iterrows()],
        "base_tlt_stats": period_stats(base["TLT"]),
    }
    T.write_json(DATA / "research.json", out)
    T.write_json(DATA / "live.json", live)
    print(json.dumps({"chosen": chosen, "timing": [entry_off, exit_off], "filter": filt,
                      "final": out["final"]["stats"], "live_note": order_note, "sources": status}, indent=1, default=str))
    return out, live


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-lseg", action="store_true")
    a = p.parse_args()
    try:
        run(use_lseg=not a.no_lseg)
    except StopRun as e:
        print("STOP:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()

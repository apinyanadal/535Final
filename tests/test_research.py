"""Offline tests for the backtest: accounting, dividends, look-ahead, and the Sanji order format.
Run: python -m pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import research as R  # noqa: E402

FEATS = ["trend", "fed", "vol", "fomc", "reopen"]


@pytest.fixture(scope="module")
def market():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2009-06-01", "2016-12-30")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.008, len(days))))
    openp = np.r_[100, close[:-1]] * np.exp(rng.normal(0, 0.002, len(days)))
    px = pd.DataFrame({"open": openp, "close": close}, index=days)
    ex = [d for d in days if d.day in (7, 8) and d.weekday() in (0, 1)]
    dv = pd.DataFrame({"ex_date": pd.to_datetime(ex), "amount": 0.25})
    auc = pd.DataFrame({"date": [d for d in days if 8 <= d.day <= 14 and d.weekday() == 3],
                        "reopening": True, "offering_bn": 22.0}).reset_index(drop=True)
    y30 = pd.Series(4 + np.cumsum(rng.normal(0, 0.05, len(days))), index=days)
    y2 = pd.Series(3 + np.cumsum(rng.normal(0, 0.04, len(days))), index=days)
    fomc = pd.Series(pd.to_datetime([d for d in days if d.day == 15 and d.month % 2 == 0]))
    data = {"TLT": {"px": px, "div": dv}}
    t = R.build_trades("TLT", data, auc, fomc, y30, y2, 5, 0)
    return dict(px=px, dv=dv, auc=auc, y30=y30, y2=y2, fomc=fomc, data=data, t=t)


def test_trade_timing(market):
    t = market["t"]
    s = market["px"].index
    for _, r in t.head(20).iterrows():
        assert s.get_loc(r["auction"]) - s.get_loc(r["entry"]) == 5
        assert r["exit"] == r["auction"]


def test_dividends_charged_only_inside_the_short(market):
    t, dv = market["t"], market["dv"]
    assert (t["div"] > 0).any()
    for _, r in t.iterrows():
        owed = dv.loc[(dv["ex_date"] > r["entry"]) & (dv["ex_date"] <= r["exit"]), "amount"].sum()
        assert r["div"] == pytest.approx(owed)


def test_account_matches_trade_returns(market):
    t = market["t"]
    zero = pd.Series(0.0, index=market["px"].index)
    led = R.simulate(market["px"], market["dv"], t, zero, 100000, 0.01, 0.5)
    compounded = 100000 * np.prod(1 + t["net_pct"].values / 100)
    assert led["equity"].iloc[-1] == pytest.approx(compounded, rel=1e-4)


def test_features_use_only_the_past(market):
    y30, y2 = market["y30"], market["y2"]
    night = y30.index[400]
    before = R.features_at(y30, y2, night)
    y30b, y2b = y30.copy(), y2.copy()
    y30b[y30b.index > night] += 5.0
    y2b[y2b.index > night] -= 5.0
    assert R.features_at(y30b, y2b, night) == before


def test_walk_forward_trains_only_on_closed_trades(market):
    t = market["t"].copy()
    w = R.walk_forward(t, FEATS, 1.0, 36, 0.5)
    for _, r in w.iterrows():
        assert r["n_train"] == int((w["exit"] < r["entry"]).sum())
    assert w["p_good"].iloc[:36].isna().all()


def test_walk_forward_ignores_future_outcomes(market):
    t = market["t"].copy()
    w1 = R.walk_forward(t.copy(), FEATS, 1.0, 36, 0.5).set_index("auction")
    k = 50
    t2 = t.sort_values("entry").reset_index(drop=True)
    t2.loc[k:, "net_pct"] = -t2.loc[k:, "net_pct"]          # flip every outcome from trade k on
    w2 = R.walk_forward(t2, FEATS, 1.0, 36, 0.5).set_index("auction")
    first = t2.loc[k, "auction"]
    common = w1.index[w1.index <= first]
    assert np.allclose(w1.loc[common, "p_good"].astype(float).fillna(-1),
                       w2.loc[common, "p_good"].astype(float).fillna(-1))


def test_sanji_order_format():
    o = R.sanji_order("auction-2027-01-13-short", pd.Timestamp("2027-01-06"), "SHT", 1700, 1234567)
    assert o == {"id": "auction-2027-01-13-short", "for": "2027-01-06", "order_type": "mkt", "action": "SHT",
                 "qty": 1700, "underlying": 1234567, "contract": "underlying", "ref": "open"}


def test_next_window_sessions():
    nx = R.next_window({"next_auction": {"date": "2027-01-13", "reopening": True, "status": "tentative"}}, 5, 0)
    assert nx["entry"] == pd.Timestamp("2027-01-06")
    assert nx["exit"] == pd.Timestamp("2027-01-13")
    assert nx["night"] == pd.Timestamp("2027-01-05")

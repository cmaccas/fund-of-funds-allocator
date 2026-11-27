import numpy as np
import pandas as pd
import pytest

from fofa.allocate import allocate, representatives
from fofa.backtest import brinson
from fofa.config import SLEEVES, load_config, load_universe
from fofa.data.nport import parse_filing_list, parse_nport, primary_doc_url
from fofa.lookthrough import HoldingsMatcher, score_holdings
from fofa.signals import fund_scores, sleeve_tilts

CFG = load_config("config.toml")
U = load_universe("data/etf_universe.csv")

NPORT = '''<?xml version="1.0"?><edgarSubmission xmlns="http://www.sec.gov/edgar/nport">
<formData><genInfo><seriesId>S000004310</seriesId><repPdDate>2024-03-31</repPdDate></genInfo>
<fundInfo><netAssets>990</netAssets></fundInfo><invstOrSecs>
<invstOrSec><name>Apple, Inc.</name><cusip>037833100</cusip><identifiers><isin value="US0378331005"/></identifiers><pctVal>6</pctVal><assetCat>EC</assetCat></invstOrSec>
<invstOrSec><name>NVIDIA Corp.</name><cusip>67066G104</cusip><identifiers><ticker value="NVDA"/></identifiers><pctVal>4</pctVal><assetCat>EC</assetCat></invstOrSec>
<invstOrSec><name>JPMorgan Chase &amp; Co</name><cusip>46625H100</cusip><pctVal>2</pctVal><assetCat>EC</assetCat></invstOrSec>
<invstOrSec><name>Cash Fund</name><pctVal>1</pctVal><assetCat>STIV</assetCat></invstOrSec>
</invstOrSecs></formData></edgarSubmission>'''


def test_nport_parse_and_urls():
    h = parse_nport(NPORT)
    assert h.series_id == "S000004310" and h.report_date == pd.Timestamp("2024-03-31") and len(h.positions) == 4
    assert h.positions.loc[1, "ticker"] == "NVDA"
    atom = ('<feed><entry><content><accession-number>0001752724-24-1</accession-number><filing-date>2024-05-29</filing-date>'
            '<filing-href>https://www.sec.gov/Archives/edgar/data/1100663/x/0001752724-24-1-index.htm</filing-href>'
            '<filing-type>NPORT-P</filing-type></content></entry></feed>')
    f = parse_filing_list(atom)
    assert primary_doc_url(f.href[0], f.accession[0]).endswith("/data/1100663/0001752724241/primary_doc.xml")


def test_lookthrough_weights_and_coverage():
    scores = pd.DataFrame({"date": pd.Timestamp("2024-03-29"), "ticker": ["AAPL", "NVDA"], "cik": [320193, 1045810],
                           "name": ["Apple Inc.", "Nvidia"], "composite": [1.0, -1.0], "quality": [1, 0], "value": [0, 0], "momentum": [0, 0]})
    m = HoldingsMatcher(scores)
    res = score_holdings(parse_nport(NPORT).positions, scores.set_index("cik"), m)
    assert res["coverage"] == pytest.approx(10 / 12)            # JPM unscored (financial); cash fund not equity
    assert res["composite"] == pytest.approx((6 * 1 - 4 * 1) / 10)  # weight-averaged over matched holdings


def test_brinson_identity():
    wb = {s: w for s, w in CFG["profiles"]["balanced"].items()}
    wp = {"us_equity": .45, "intl_equity": .15, "bonds": .30, "real_assets": .10, "cash": 0}
    rb = {"us_equity": .02, "intl_equity": -.01, "bonds": .005, "real_assets": .01, "cash": .003}
    rp = {"us_equity": .025, "intl_equity": -.012, "bonds": .004, "real_assets": .02}
    al, se = brinson(wp, rp, wb, rb)
    port = sum(wp[s] * rp.get(s, rb[s]) for s in wp)
    bench = sum(wb[s] * rb[s] for s in wb)
    assert sum(al.values()) + sum(se.values()) == pytest.approx(port - bench)


def _fake_scores():
    rng = np.random.default_rng(0)
    met = pd.DataFrame({"available": True, "vol": rng.uniform(.05, .25, len(U)), "trend": rng.normal(0, 1, len(U)),
                        "mom_12_1": 0.0, "yield": rng.uniform(0, .05, len(U)), "addv": rng.lognormal(18, 1, len(U))}, index=U.index)
    return fund_scores(met, U, U["expense_ratio"], 0.02, {"IVV": 1.0, "XLK": -1.0}, CFG["signals"]["fund"])


def test_fund_scores_drop_missing_signals():
    sc = _fake_scores()
    assert sc.loc["AGG", "z_lookthrough"] != sc.loc["AGG", "z_lookthrough"]   # bonds: no look-through, not zero
    assert sc["score"].notna().all()


def test_allocation_respects_sleeves_caps_and_substitutes():
    sc = _fake_scores()
    reps = representatives(sc)
    assert not reps["exposure"].duplicated().any()
    rng = np.random.default_rng(1)
    A = rng.normal(0, .01, (300, len(reps)))
    cov = pd.DataFrame(np.cov(A.T) * 252 + np.eye(len(reps)) * 0.01, index=reps.index, columns=reps.index)
    target = {"us_equity": .45, "intl_equity": .15, "bonds": .30, "real_assets": .10, "cash": 0.0}
    w = allocate(sc, cov, target, CFG)
    ac = CFG["allocation"]
    assert w.sum() == pytest.approx(1)
    got = w.groupby(U["sleeve"].reindex(w.index)).sum()
    for s, t in target.items():
        assert got.get(s, 0) == pytest.approx(t, abs=0.02)        # min-weight trimming can shift a little
    assert len(w) <= ac["max_funds"] and w.max() <= ac["max_weight"] + 0.02
    sectors = w[U["exposure"].reindex(w.index).str.startswith("US sector")]
    assert (sectors <= ac["sector_cap"] + 0.02).all()
    assert not U["exposure"].reindex(w.index).duplicated().any()   # never two funds for one exposure


def test_sleeve_tilts_stay_in_bands():
    from fofa.demo import make_demo_market
    m = make_demo_market(U)
    for d in ["2018-06-29", "2020-04-30", "2022-09-30", "2025-12-31"]:
        for p, pol in CFG["profiles"].items():
            t, _ = sleeve_tilts(m, pd.Timestamp(d), CFG["benchmark"], pol, CFG["allocation"]["band"], CFG["signals"]["sleeve"], 0.02)
            assert sum(t.values()) == pytest.approx(1)
            for s in SLEEVES:
                if s != "cash":
                    assert t[s] >= 0 and abs(t[s] - pol[s]) <= CFG["allocation"]["band"] + 1e-9


def test_relative_tilts_are_zero_sum_unless_risk_off():
    from fofa.demo import make_demo_market
    m = make_demo_market(U)
    pol = CFG["profiles"]["balanced"]
    for d in pd.date_range("2018-01-31", "2026-06-30", freq="QE"):
        t, det = sleeve_tilts(m, d, CFG["benchmark"], pol, 0.10, CFG["signals"]["sleeve"], 0.02)
        sig = [det[s]["signal"] for s in SLEEVES if s != "cash" and pol[s] > 0]
        if np.mean(sig) >= 0:
            assert t["cash"] == pytest.approx(pol["cash"], abs=1e-9)   # no risk-off: cash unchanged
        else:
            assert t["cash"] > pol["cash"]                              # risk-off: cash rises


def test_benchmark_aware_allocation_keeps_core():
    from fofa.allocate import benchmark_weights
    sc = _fake_scores()
    reps = representatives(sc)
    rng = np.random.default_rng(2)
    A = rng.normal(0, .01, (300, len(reps)))
    cov = pd.DataFrame(np.cov(A.T) * 252 + np.eye(len(reps)) * 0.01, index=reps.index, columns=reps.index)
    target = {"us_equity": .45, "intl_equity": .15, "bonds": .30, "real_assets": .10, "cash": 0.0}
    b = benchmark_weights(reps, U["exposure"], target, CFG["benchmark"])
    assert b.sum() == pytest.approx(1 - 0.0, abs=1e-9) or b.sum() == pytest.approx(sum(target.values()))
    w = allocate(sc, cov, target, CFG, universe_exposure=U["exposure"])
    core = b.idxmax()                                      # the US total-market representative
    assert U.at[core, "exposure"] == "US total market" and w.get(core, 0) > 0.25   # core can exceed the satellite cap
    assert w.sum() == pytest.approx(1)

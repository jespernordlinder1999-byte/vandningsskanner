"""Kör hela skanningen: hämtar data, letar vändningssetups, räknar backtest
och skriver docs/data.json + docs/index.html.

    python run.py          # riktig data från Yahoo Finance
    python run.py --demo   # påhittad data, för att testa utan internet

Skannern föreslår inga trades. Den hittar setups som bildas just nu och visar
nivåerna att bevaka. Beslutet tar du.
"""
import json
import os
import sys
import zlib
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from scanner import config as C
from scanner.indicators import compute_votes, regime_weights
from scanner.analysis import find_levels, split_levels
from scanner.setups import prep, evaluate, candidate_mask, evaluate_pullback, pullback_mask, evaluate_all, MIN_QUALITY
from scanner import backtest as BT
from scanner import sentiment as SENT

ROOT = Path(__file__).parent
DOCS = ROOT / "docs"
LOG = DOCS / "setup_log.csv"


# ---------- Data ----------

def fetch_real(ticker):
    import yfinance as yf
    df = yf.Ticker(ticker).history(period=C.HISTORY, interval="1d", auto_adjust=True)
    if df is None or df.empty:
        return None
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    today = pd.Timestamp(dt.datetime.now(dt.timezone.utc).date())
    df = df[df.index < today]  # ta bort dagens ofärdiga candle (viktigt för krypto)
    return df.dropna(subset=["close"])


def fetch_demo(ticker, n=1500):
    rng = np.random.default_rng(zlib.crc32(ticker.encode()))
    vol = 0.035 if "USD" in ticker else rng.uniform(0.012, 0.025)
    # Medelåtergång runt en långsam trend ger bottnar och toppar som i en riktig graf
    trend = np.cumsum(rng.normal(0.0003, 0.004, n))
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.97 * x[i - 1] + rng.normal(0, vol)
    close = 100 * np.exp(trend + x)
    r = np.diff(np.log(close), prepend=np.log(close[0]))
    op = close * np.exp(-r * rng.uniform(0.2, 0.8, n))
    hi = np.maximum(op, close) * np.exp(np.abs(rng.normal(0, vol / 2.5, n)))
    lo = np.minimum(op, close) * np.exp(-np.abs(rng.normal(0, vol / 2.5, n)))
    v = rng.lognormal(14, 0.35, n) * (1 + 8 * np.abs(r))
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize() - pd.Timedelta(days=1), periods=n)
    return pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close, "volume": v}, index=idx)


SECTORS_DEMO = ["Teknik", "Finans", "Industri", "Hälsovård", "Konsument", "Energi", "Fastigheter", "Material"]


def fetch_meta(ticker, market, demo):
    """Bransch och rapportdatum (historiska och kommande)."""
    if market == "Krypto":
        return "Krypto", []
    if demo:
        rng = np.random.default_rng(zlib.crc32(ticker.encode()) + 1)
        start = pd.Timestamp.today().normalize() - pd.DateOffset(years=6) + pd.Timedelta(days=int(rng.integers(0, 90)))
        return SECTORS_DEMO[zlib.crc32(ticker.encode()) % len(SECTORS_DEMO)], list(pd.date_range(start, periods=26, freq="91D"))
    import yfinance as yf
    sector, earn = None, []
    tk = yf.Ticker(ticker)
    try:
        sector = (tk.info or {}).get("sector")
    except Exception:
        pass
    try:
        ed = tk.get_earnings_dates(limit=40)
        if ed is not None and len(ed):
            earn = [pd.Timestamp(x).tz_localize(None) if pd.Timestamp(x).tzinfo else pd.Timestamp(x) for x in ed.index]
    except Exception:
        pass
    return sector, earn


# ---------- Hjälp ----------

def fp(x):
    """Pris i svensk stil: 1 234 / 27,85 / 0,2240"""
    d = 0 if abs(x) >= 1000 else 2 if abs(x) >= 10 else 4
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def r6(x):
    return None if x is None or not np.isfinite(x) else float(f"{x:.6g}")


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ---------- Analys av ett instrument ----------

def analyze(ticker, name, market, df, P):
    t = len(df) - 1
    close, a = float(df.close.iloc[-1]), float(P["atr"].iloc[-1])
    levels = find_levels(df, a)
    sup, res = split_levels(levels, close)

    # Vändningssetup idag (botten eller topp, den med högst kvalitet)
    found = evaluate_all(df, P, t, levels)
    # Bästa giltiga setup först, annars den med högst kvalitet
    setup = max(found, key=lambda s: (s["valid"], s["quality"])) if found else None
    d = lambda i: df.index[i].strftime("%Y-%m-%d")
    if setup:
        setup["ext_date"] = d(setup.pop("ext_i"))
        if setup["div_info"]:
            setup["div_info"]["prev_date"] = d(setup["div_info"].pop("prev_i"))
            setup["div_info"]["ext_date"] = setup["ext_date"]

    # Närmar sig en stark nivå (ingen setup än, men värd att ha på radarn)
    approach = None
    if not setup:
        if sup and sup[0]["touches"] >= 3 and (close - sup[0]["price"]) / a <= 1.0 and close < P["ema20"].iloc[-1]:
            approach = {"side": 1, "price": sup[0]["price"], "touches": sup[0]["touches"],
                        "dist_atr": round((close - sup[0]["price"]) / a, 2), "dist_pct": round(100 * (sup[0]["price"] / close - 1), 2)}
        elif res and res[0]["touches"] >= 3 and (res[0]["price"] - close) / a <= 1.0 and close > P["ema20"].iloc[-1]:
            approach = {"side": -1, "price": res[0]["price"], "touches": res[0]["touches"],
                        "dist_atr": round((res[0]["price"] - close) / a, 2), "dist_pct": round(100 * (res[0]["price"] / close - 1), 2)}

    # Indikatorröster som kontext (vid en botten pekar trenden normalt fortfarande ner)
    votes, info = compute_votes(df)
    vrow = votes.iloc[-1]
    groups, vote_list = {}, []
    for g, cols in info["groups"].items():
        b = int((vrow[cols] > 0).sum()); s = int((vrow[cols] < 0).sum())
        groups[g] = {"bull": b, "bear": s, "neutral": len(cols) - b - s, "n": len(cols)}
        vote_list += [{"name": c_, "group": g, "vote": int(vrow[c_])} for c_ in cols]
    adx_now = float(info["adx"].iloc[-1])
    regime = regime_weights(adx_now)[2]

    if setup:
        status = "SETUP" if setup["valid"] else ("SVAG_RR" if setup["quality"] >= MIN_QUALITY else "SVAG_Q")
    elif approach:
        status = "NARMAR"
    else:
        status = "INGEN"

    tail = df.tail(C.CHART_BARS)
    bars = {"t": [d_.strftime("%Y-%m-%d") for d_ in tail.index],
            **{k[0]: [r6(x) for x in tail[k]] for k in ("open", "high", "low", "close", "volume")}}
    line = lambda s: [r6(v) for v in s.tail(C.CHART_BARS)]
    return {
        "ticker": ticker, "name": name, "market": market, "date": d(t), "status": status,
        "close": r6(close), "chg1d": round(100 * (close / df.close.iloc[-2] - 1), 2),
        "chg20d": round(100 * (close / df.close.iloc[-21] - 1), 2),
        "atr": r6(a), "atr_pct": round(100 * a / close, 2), "rsi": round(float(P["rsi"].iloc[-1]), 1),
        "adx": round(adx_now, 1), "regime": regime,
        "above200": bool(np.isfinite(P["sma200"].iloc[-1]) and close > P["sma200"].iloc[-1]),
        "setup": setup, "approach": approach, "groups": groups, "votes": vote_list,
        "supports": sup, "resistances": res,
        "levels": [x for x in levels if abs(x["price"] / close - 1) < 0.35],
        "bars": bars, "ema20": line(P["ema20"]), "sma50": line(P["sma50"]), "sma200": line(P["sma200"]),
        "rsi_hist": line(P["rsi"]),
        "rs_rank": r6(float(P["rs_rank"].iloc[-1])) if np.isfinite(P["rs_rank"].iloc[-1]) else None,
        "rel20": r6(float(P["rel20"].iloc[-1])) if np.isfinite(P["rel20"].iloc[-1]) else None,
    }


# ---------- Loggbok ----------

def update_log(results, data):
    cols = ["date", "ticker", "name", "type", "stage", "quality", "ext_date", "price", "invalid", "t1", "rr1"]
    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=cols)
    for r in results:
        s = r["setup"]
        if s and s["valid"] and not ((log.ticker == r["ticker"]) & (log.ext_date == s["ext_date"])).any():
            p = s["plan"]
            log.loc[len(log)] = [r["date"], r["ticker"], r["name"], s["type"], s["stage"], s["quality"],
                                 s["ext_date"], p["price"], p["invalid"], p["t1"], p["rr1"]]
    log.to_csv(LOG, index=False)
    out = []
    for _, row in log.iterrows():
        df = data.get(row.ticker)
        o = None
        if df is not None:
            side = 1 if row.type == "Möjlig botten" else -1
            ix = df.index.get_indexer([pd.Timestamp(row.date)])[0]
            if ix >= 0:
                o = BT.outcome(df, ix, side, {"price": row.price, "invalid": row.invalid, "t1": row.t1})
        out.append({**{k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in cols},
                    "res": o["res"] if o else "Pågår", "R": round(o["R"], 2) if o else None})
    return out[::-1][:200]


# ---------- Topp 10 för morgonanalysen ----------

def write_top10(results, generated, demo):
    """Kompakt sammanfattning som den schemalagda Claude-analysen läser (docs/top10.md och .json)."""
    pick = [r for r in results if r["status"] == "SETUP"][:C.TOP_N]
    extra = [r for r in results if r["status"] in ("FILTRERAD", "SVAG_RR")][:5]
    def row(r):
        s, p = r["setup"], r["setup"]["plan"]
        trig = s.get("entry_mode") == "trigger"
        soc = r.get("social") or {}
        h = soc.get("h24") or {}
        return {"ticker": r["ticker"], "name": r["name"], "market": r["market"], "sector": r.get("sector"),
                "status": r["status"], "type": s["type"], "stage": s["stage"], "quality": s["quality"],
                "expR": s.get("expR"), "close": r["close"], "chg1d": r["chg1d"],
                "entry": p["trigger"] if trig else p["price"], "entry_mode": s.get("entry_mode"),
                "invalid": p["invalid"], "t1": p["t1"], "t2": p["t2"], "rr": p.get("rr_trig") if trig else p["rr1"],
                "better_entry": p.get("better_entry"), "earn_days": s.get("earn_days"), "filtered": s.get("filtered"),
                "ok": [c["key"] for c in s["checks"] if c["ok"]], "missing": [c["key"] for c in s["checks"] if not c["ok"]],
                "social_24h": {"n": h.get("n"), "bull_pct": h.get("bull_pct"), "bear_pct": h.get("bear_pct"),
                               "change_pct": soc.get("change_pct")} if soc else None}
    top = {"generated": generated, "demo": demo, "setups": [row(r) for r in pick], "watch": [row(r) for r in extra]}
    (DOCS / "top10.json").write_text(json.dumps(clean(top), ensure_ascii=False, indent=1), encoding="utf-8")
    L = [f"# Skannerns topp {C.TOP_N}, {generated}{' (DEMO, påhittad data)' if demo else ''}", ""]
    for title, lst in (("Setups", top["setups"]), ("Bevaka (filtrerade eller för dålig vinst/risk just nu)", top["watch"])):
        L.append(f"## {title}")
        if not lst:
            L.append("Inga.")
        for i, x in enumerate(lst, 1):
            L.append(f"{i}. **{x['name']} ({x['ticker']}, {x['market']}{', ' + x['sector'] if x['sector'] else ''})**: "
                     f"{x['type']}, {x['stage'].lower()}, kvalitet {x['quality']:.0f}"
                     + (f", historiskt {x['expR']:+.2f} R" if x['expR'] is not None else "") + ".")
            L.append(f"   Kurs {x['close']} ({x['chg1d']:+.1f} %). Entry {'över' if 'botten' in x['type'] or 'upptrend' in x['type'] else 'under'} "
                     f"{x['entry']:.4g} ({'trigger' if x['entry_mode'] == 'trigger' else 'stängning'}), ogiltig {x['invalid']:.4g}, "
                     f"mål 1 {x['t1']:.4g}, mål 2 {x['t2']:.4g}, vinst/risk {x['rr']}.")
            if x["better_entry"]:
                L.append(f"   Bättre läge vid rekyl till {x['better_entry']:.4g}.")
            L.append(f"   Uppfyllt: {', '.join(x['ok'])}. Saknas: {', '.join(x['missing']) or '-'}.")
            if x["filtered"]:
                L.append(f"   Filtrerad: {', '.join(x['filtered'])}.")
            if x["earn_days"] is not None:
                L.append(f"   Rapport om {x['earn_days']} handelsdagar.")
            if x["social_24h"] and x["social_24h"]["n"]:
                sc = x["social_24h"]
                L.append(f"   Sociala medier 24 h: {sc['n']} inlägg, {sc['bull_pct']} % positiva, {sc['bear_pct']} % negativa"
                         + (f", {sc['change_pct']:+d} % mot dygnet innan" if sc['change_pct'] is not None else "") + ".")
        L.append("")
    (DOCS / "top10.md").write_text("\n".join(L), encoding="utf-8")


# ---------- Main ----------

FAMILIES = [("reversal", evaluate, candidate_mask), ("pullback", evaluate_pullback, pullback_mask)]


def main():
    demo = "--demo" in sys.argv
    DOCS.mkdir(exist_ok=True)
    fetch = fetch_demo if demo else fetch_real
    results, recs, failed, data, meta = [], [], [], {}, {}
    # 1. Hämta allt först (behövs för relativ styrka)
    for market, tickers in C.UNIVERSE.items():
        for tk, name in tickers.items():
            try:
                df = fetch(tk)
                if df is None or len(df) < 300:
                    failed.append(tk); continue
                data[tk], meta[tk] = df, (name, market)
                sec, earn = fetch_meta(tk, market, demo)
                meta[tk] = (name, market, sec, earn)
            except Exception as e:
                print(f"FEL {tk}: {e}"); failed.append(tk)
    bench = {}
    for market, bt_ in C.BENCH.items():
        try:
            b = data[bt_] if bt_ in data else fetch(bt_)
            if b is not None:
                bench[market] = b.close
        except Exception as e:
            print(f"Index {bt_} saknas: {e}")
    # 2. RS-rank: 6-månadersavkastning som percentil mot alla andra instrument, dag för dag
    panel = pd.DataFrame({tk: df.close for tk, df in data.items()}).sort_index().ffill()
    rs_rank = panel.pct_change(126).rank(axis=1, pct=True) * 100
    # Branschens RS: snittet av RS-rank för bolagen i samma bransch (minst 3 bolag)
    by_sec = {}
    for tk, m in meta.items():
        if m[2]:
            by_sec.setdefault(m[2], []).append(tk)
    sector_rs = {sec: rs_rank[tks].mean(axis=1) for sec, tks in by_sec.items() if len(tks) >= 3 and sec != "Krypto"}
    # 3. Analys och backtest per instrument
    for tk, df in data.items():
        name, market, sec, earn = meta[tk]
        try:
            bser = bench.get(market) if C.BENCH.get(market) != tk else None
            P = prep(df, bser, rs_rank[tk], sector_rs.get(sec), earn)
            r = analyze(tk, name, market, df, P)
            r["sector"] = sec
            inst = BT.setup_records(df, P, market, FAMILIES, find_levels)
            r["bt"] = BT.summarize_setups(inst)
            recs += inst
            results.append(r)
            s = r["setup"]
            print(f"OK  {tk:12s} {r['status']:8s} {(s['type'] + ' ' + s['stage'] + ' q' + str(s['quality'])) if s else ''}")
        except Exception as e:  # ett trasigt instrument ska inte stoppa resten
            import traceback; traceback.print_exc()
            print(f"FEL {tk}: {e}")
            failed.append(tk)

    # Datadriven viktning: förväntat R per setup från historiken
    models = BT.fit_models(recs)
    filters = BT.decide_filters(recs)
    for r in results:
        s = r["setup"]
        if not s:
            continue
        s["expR"] = BT.predict(s, models)
        s["model_trusted"] = bool(models.get(s["family"], {}).get("trusted"))
        # Entry-läge: trigger om det har gett bättre utfall historiskt
        s["entry_mode"] = "trigger" if filters.get("trigger", {}).get("on") else "close"
        if s["entry_mode"] == "trigger" and r["status"] == "SETUP" and s["plan"].get("rr_trig", 0) < 2:
            r["status"] = "SVAG_RR"
        # Aktiva filter
        ok = {c["key"]: c["ok"] for c in s["checks"]}
        why = []
        if filters.get("market", {}).get("on") and ok.get("market") is False:
            why.append("Marknaden går åt fel håll")
        if filters.get("weekly", {}).get("on") and ok.get("weekly") is False:
            why.append("Veckografen bekräftar inte")
        if filters.get("sector", {}).get("on") and ok.get("sector") is False:
            why.append("Fel branschstyrka")
        if filters.get("earnings", {}).get("on") and s.get("earn_days") is not None and s["earn_days"] <= 5:
            why.append(f"Rapport om {s['earn_days']} handelsdagar")
        s["filtered"] = why
        if why and r["status"] == "SETUP":
            r["status"] = "FILTRERAD"
    # Vad allmänheten tycker (senaste 48 h) för setups, nära nivåer, och BTC/ETH
    social_errors = {}
    want = [r for r in results if r["status"] in ("SETUP", "SVAG_RR", "FILTRERAD", "NARMAR") or r["market"] == "Krypto"]
    want.sort(key=lambda r: {"SETUP": 0, "FILTRERAD": 1, "SVAG_RR": 2, "NARMAR": 3}.get(r["status"], 4))
    src = None if demo else SENT.Sources()
    for r in want[:C.SOCIAL_MAX]:
        try:
            r["social"] = SENT.demo(r["ticker"], r["market"]) if demo else SENT.collect(src, r["ticker"], r["name"], r["market"])
        except Exception as e:
            print(f"Sentiment {r['ticker']}: {e}")
    if src:
        social_errors = src.errors
        hist = DOCS / "sentiment_history.csv"
        rows = [f"{r['date']},{r['ticker']},{r['social']['h24']['n']},{r['social']['h24']['bull']},{r['social']['h24']['bear']}"
                for r in results if r.get("social")]
        new = not hist.exists()
        with open(hist, "a", encoding="utf-8") as fh:
            if new:
                fh.write("date,ticker,n24,bull24,bear24\n")
            fh.write("\n".join(rows) + ("\n" if rows else ""))

    # Bantad data för instrument utan något att visa (håller sidan liten)
    for r in results:
        if r["status"] in ("INGEN", "SVAG_Q"):
            for k in ("bars", "ema20", "sma50", "sma200", "rsi_hist", "votes", "levels"):
                r[k] = None
    order = {"SETUP": 0, "SVAG_RR": 1, "FILTRERAD": 2, "NARMAR": 3, "SVAG_Q": 4, "INGEN": 5}
    # Sortera på förväntat R om modellen höll på osedd data, annars på kvalitet
    def rank(s):
        if s.get("model_trusted") and s.get("expR") is not None:
            return -(s["expR"] * 100 + s["quality"] / 100)
        return -s["quality"]
    results.sort(key=lambda r: (order[r["status"]], rank(r["setup"]) if r["setup"] else 0,
                                r["approach"]["dist_atr"] if r["approach"] else 0))
    payload = {
        "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "demo": demo,
        "settings": {"history": C.HISTORY, "min_rr": 2.0, "max_bars": 20, "min_quality": 40, "top_n": C.TOP_N},
        "instruments": results, "backtest": {**(BT.summarize_setups(recs) or {}), "models": models}, "filters": filters, "social_errors": social_errors,
        "social_sources": ["StockTwits", "Bluesky"] + (["Reddit"] if os.environ.get("REDDIT_CLIENT_ID") else []),
        "log": [] if demo else update_log(results, data), "failed": failed,
    }
    write_top10(results, payload["generated"], demo)
    alog = DOCS / "alerts_log.json"
    payload["alerts"] = json.loads(alog.read_text(encoding="utf-8"))[-50:] if alog.exists() else []
    js = json.dumps(clean(payload), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (DOCS / "data.json").write_text(js, encoding="utf-8")
    tpl = (ROOT / "template.html").read_text(encoding="utf-8")
    lib = (ROOT / "vendor" / "lightweight-charts.standalone.production.js").read_text(encoding="utf-8")
    html = tpl.replace("/*__LIB__*/", lib).replace("/*__DATA__*/null", js.replace("</", "<\\/"))
    (DOCS / "index.html").write_text(html, encoding="utf-8")
    print(f"\nKlart: {len(results)} instrument, {len(failed)} misslyckades: {failed}")


if __name__ == "__main__":
    main()

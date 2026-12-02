"""Bevakning under börstid: skickar push-notis när något händer i en setup.

Körs var 30:e minut av GitHub Actions. Läser nattens docs/data.json och kollar dagens kurser (5-minutersdata):
- TRIGGER: priset passerade triggern (köp över / sälj under) inom 3 handelsdagar efter setupen
- OGILTIG: priset gick till ogiltignivån, setupen är död
- BÄTTRE LÄGE: en setup med för dålig vinst/risk har rekylerat till nivån där vinst/risk blir 2
- NIVÅ NÅDD: ett instrument som närmade sig ett starkt stöd/motstånd har nått det

Notiser skickas via ntfy (gratis app). Sätt NTFY_TOPIC som GitHub-secret.
    python watch.py           # riktigt läge
    python watch.py --dry     # skriv bara ut, skicka inget
"""
import json
import os
import sys
import datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).parent
DOCS = ROOT / "docs"
STATE = DOCS / "alerts_state.json"
LOG = DOCS / "alerts_log.json"
SE, NY = ZoneInfo("Europe/Stockholm"), ZoneInfo("America/New_York")


def market_open(market, now):
    if market == "Krypto":
        return True
    if market == "Sverige":
        t = now.astimezone(SE)
        return t.weekday() < 5 and dt.time(9, 0) <= t.time() <= dt.time(17, 35)
    t = now.astimezone(NY)
    return t.weekday() < 5 and dt.time(9, 30) <= t.time() <= dt.time(16, 5)


def fmt(x):
    d = 0 if abs(x) >= 1000 else 2 if abs(x) >= 10 else 4
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def fetch_intraday(tickers):
    import yfinance as yf
    out = {}
    if not tickers:
        return out
    df = yf.download(tickers, period="5d", interval="5m", group_by="ticker", progress=False, auto_adjust=True, threads=True)
    for tk in tickers:
        try:
            d = df[tk] if isinstance(df.columns, pd.MultiIndex) else df
            d = d.rename(columns=str.lower)[["high", "low", "close"]].dropna()
            if len(d):
                out[tk] = d
        except Exception:
            continue
    return out


def events_for(r, bars, now):
    """Vilka händelser har inträffat sedan setup-dagen?"""
    ev = []
    after = bars[bars.index.tz_convert("UTC").date > pd.Timestamp(r["date"]).date()]
    if after.empty:
        return ev
    hi, lo, last = after.high.cummax(), after.low.cummin(), float(after.close.iloc[-1])
    days = sorted(set(after.index.tz_convert("UTC").date))
    s = r.get("setup")

    def first(cond):
        idx = cond[cond].index
        return idx[0] if len(idx) else None

    if s and r["status"] in ("SETUP", "FILTRERAD", "SVAG_RR"):
        side, p = s["side"], s["plan"]
        t_inv = first(lo <= p["invalid"]) if side > 0 else first(hi >= p["invalid"])
        trig = p.get("trigger")
        t_trig = None
        if trig is not None and len(days) <= 3:
            t_trig = first(hi >= trig) if side > 0 else first(lo <= trig)
        if t_trig is not None and (t_inv is None or t_trig < t_inv) and r["status"] != "SVAG_RR":
            ev.append(("TRIGGER", 5, f"{r['name']}: {'köp' if side > 0 else 'sälj'}-trigger {fmt(trig)} passerad (nu {fmt(last)}). "
                                     f"Ogiltig {'under' if side > 0 else 'över'} {fmt(p['invalid'])}, mål 1 {fmt(p['t1'])}, "
                                     f"vinst/risk {str(p.get('rr_trig', p['rr1'])).replace('.', ',')}.", ["rotating_light"]))
        elif t_inv is not None:
            ev.append(("OGILTIG", 3, f"{r['name']}: {s['type'].lower()} ogiltig, priset nådde {fmt(p['invalid'])} (nu {fmt(last)}).", ["x"]))
        be = p.get("better_entry")
        if r["status"] == "SVAG_RR" and be is not None and t_inv is None:
            t_be = first(lo <= be) if side > 0 else first(hi >= be)
            if t_be is not None:
                ev.append(("BÄTTRE LÄGE", 4, f"{r['name']}: rekyl till {fmt(be)} (nu {fmt(last)}). Vinst/risk är nu cirka 2 "
                                            f"mot mål 1 {fmt(p['t1'])}, ogiltig {fmt(p['invalid'])}.", ["dart"]))
    a = r.get("approach")
    if r["status"] == "NARMAR" and a:
        lvl = a["price"]
        t_hit = first(lo <= lvl * 1.002) if a["side"] > 0 else first(hi >= lvl * 0.998)
        if t_hit is not None:
            ev.append(("NIVÅ NÅDD", 3, f"{r['name']}: nådde {'stödet' if a['side'] > 0 else 'motståndet'} {fmt(lvl)} "
                                       f"({a['touches']} tidigare vändningar), nu {fmt(last)}. Kolla om en vändning bildas.", ["eyes"]))
    return ev


def notify(title, msg, prio, tags, click):
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        return False
    import requests
    try:
        requests.post(f"https://ntfy.sh/{topic}", data=msg.encode("utf-8"), timeout=15, headers={
            "Title": title.encode("utf-8"), "Priority": str(prio), "Tags": ",".join(tags), **({"Click": click} if click else {})})
        return True
    except Exception as e:
        print("ntfy-fel:", e)
        return False


def main():
    dry = "--dry" in sys.argv
    now = dt.datetime.now(dt.timezone.utc)
    data = json.loads((DOCS / "data.json").read_text(encoding="utf-8"))
    if data.get("demo"):
        print("data.json är demo-data, inga larm.")
        return
    watch = [r for r in data["instruments"] if r["status"] in ("SETUP", "FILTRERAD", "SVAG_RR", "NARMAR")
             and market_open(r["market"], now)]
    if not watch:
        print("Inget att bevaka just nu (stängda marknader eller inga setups).")
        return
    bars = fetch_intraday([r["ticker"] for r in watch])
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    log = json.loads(LOG.read_text()) if LOG.exists() else []
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    page = os.environ.get("PAGE_URL") or (f"https://{repo.split('/')[0]}.github.io/{repo.split('/')[1]}/" if "/" in repo else "")
    sent = 0
    for r in watch:
        if r["ticker"] not in bars:
            continue
        key_base = f"{r['ticker']}|{(r.get('setup') or {}).get('ext_date') or r['date']}"
        for kind, prio, msg, tags in events_for(r, bars[r["ticker"]], now):
            key = f"{key_base}|{kind}"
            if key in state:
                continue
            title = f"{kind}: {r['name']}"
            print(title, "-", msg)
            if not dry:
                notify(title, msg, prio, tags, page + "#" + r["ticker"] if page else None)
                state[key] = now.isoformat()
                log.append({"time": now.strftime("%Y-%m-%d %H:%M"), "ticker": r["ticker"], "name": r["name"], "kind": kind, "msg": msg})
            sent += 1
    if not dry:
        # rensa tillstånd äldre än 14 dagar
        cutoff = (now - dt.timedelta(days=14)).isoformat()
        state = {k: v for k, v in state.items() if v >= cutoff}
        STATE.write_text(json.dumps(state, ensure_ascii=False, indent=0))
        LOG.write_text(json.dumps(log[-300:], ensure_ascii=False, indent=0))
    print(f"{len(watch)} bevakade, {sent} nya larm.")


if __name__ == "__main__":
    main()

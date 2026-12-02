"""Backtest: gav hög poäng historiskt bättre avkastning än slumpen?"""
import numpy as np
import pandas as pd

BUCKETS = [(-101, -60, "≤ -60"), (-60, -35, "-60 till -35"), (-35, -10, "-35 till -10"),
           (-10, 10, "-10 till 10"), (10, 35, "10 till 35"), (35, 60, "35 till 60"), (60, 101, "≥ 60")]


def instrument_frame(close, comp, votes, gs, fwd):
    f = pd.DataFrame({"comp": comp, "fwd": close.shift(-fwd) / close - 1})
    f = pd.concat([f, gs.add_prefix("g_"), votes.add_prefix("v_")], axis=1)
    return f.dropna(subset=["comp", "fwd"]).iloc[200:]  # hoppa över uppvärmningen


def summarize(frames, vote_cols, threshold):
    if not frames:
        return None
    all_ = pd.concat(frames, ignore_index=True)
    base_ret, base_up = all_.fwd.mean(), (all_.fwd > 0).mean()
    buckets = []
    for lo, hi, lab in BUCKETS:
        s = all_[(all_.comp > lo) & (all_.comp <= hi)]
        if len(s):
            buckets.append({"label": lab, "n": int(len(s)), "avg": round(100 * s.fwd.mean(), 2),
                            "up": round(100 * (s.fwd > 0).mean(), 1)})
    def side(mask):
        s = all_[mask]
        return {"n": int(len(s)), "avg": round(100 * s.fwd.mean(), 2) if len(s) else None,
                "up": round(100 * (s.fwd > 0).mean(), 1) if len(s) else None}
    groups = {}
    for g in ("trend", "osc", "vol"):
        col = "g_" + g
        groups[g] = {"long": side(all_[col] >= 50), "short": side(all_[col] <= -50)}
    voters = []
    for v in vote_cols:
        col = "v_" + v
        up, dn = all_[all_[col] > 0].fwd, all_[all_[col] < 0].fwd
        if len(up) > 30 and len(dn) > 30:
            voters.append({"name": v, "spread": round(100 * (up.mean() - dn.mean()), 2),
                           "n_long": int(len(up)), "n_short": int(len(dn))})
    voters.sort(key=lambda x: -x["spread"])
    return {"n_days": int(len(all_)), "base_avg": round(100 * base_ret, 2), "base_up": round(100 * base_up, 1),
            "buckets": buckets, "long": side(all_.comp >= threshold), "short": side(all_.comp <= -threshold),
            "groups": groups, "voters": voters}


def per_instrument(f, threshold):
    def side(s):
        return {"n": int(len(s)), "avg": round(100 * s.fwd.mean(), 2) if len(s) else None,
                "up": round(100 * (s.fwd > 0).mean(), 1) if len(s) else None}
    return {"base": side(f), "long": side(f[f.comp >= threshold]), "short": side(f[f.comp <= -threshold])}


# ---------- Backtest av vändningssetups ----------

def outcome(df, t, side, plan, max_bars=20):
    """Nåddes mål 1 före ogiltignivån? Utfall i R (1 R = avståndet till ogiltignivån)."""
    entry, inv, t1 = plan["price"], plan["invalid"], plan["t1"]
    risk = abs(entry - inv)
    if risk <= 0:
        return None
    after = df.iloc[t + 1:t + 1 + max_bars]
    for _, b in after.iterrows():
        if side > 0:
            if b.low <= inv: return {"res": "Ogiltig", "R": -1.0}
            if b.high >= t1: return {"res": "Mål 1", "R": (t1 - entry) / risk}
        else:
            if b.high >= inv: return {"res": "Ogiltig", "R": -1.0}
            if b.low <= t1: return {"res": "Mål 1", "R": (entry - t1) / risk}
    if len(after) < max_bars:
        return None  # inte avgjort än
    last = after.close.iloc[-1]
    return {"res": "Tiden ute", "R": side * (last - entry) / risk}


def outcome_trigger(df, t, side, plan, wait=3, max_bars=20):
    """Entry först när priset passerar triggern inom 3 dagar. Ej utlöst = ingen trade (0 R)."""
    trig, inv, t1 = plan["trigger"], plan["invalid"], plan["t1"]
    O, H, L = (df[k].to_numpy(float) for k in ("open", "high", "low"))
    n = len(df)
    for j in range(t + 1, min(t + 1 + wait, n)):
        if (side > 0 and L[j] <= inv) or (side < 0 and H[j] >= inv):
            return {"res_t": "Ogiltig före entry", "R_t": 0.0, "trig": False}
        if (side > 0 and H[j] >= trig) or (side < 0 and L[j] <= trig):
            entry = max(trig, O[j]) if side > 0 else min(trig, O[j])
            risk = abs(entry - inv)
            if risk <= 0 or (t1 - entry) * side <= 0:
                return {"res_t": "Gap förbi mål", "R_t": 0.0, "trig": False}
            if (side > 0 and L[j] <= inv) or (side < 0 and H[j] >= inv):
                return {"res_t": "Ogiltig", "R_t": -1.0, "trig": True}
            o = outcome(df, j, side, {"price": entry, "invalid": inv, "t1": t1}, max_bars)
            if o is None:
                return None
            return {"res_t": o["res"], "R_t": o["R"], "trig": True}
    if t + wait >= n:
        return None
    return {"res_t": "Ej utlöst", "R_t": 0.0, "trig": False}


def setup_records(df, P, market, families, find_levels):
    """Går igenom historiken och sparar första setupen per swing-punkt (och första bekräftelsen).
    families: lista med (namn, evaluate-funktion, mask-funktion)."""
    recs = []
    n = len(df)
    lv_cache = {}
    for fam, evaluate, mask_fn in families:
        for side in (1, -1):
            mask = mask_fn(df, P, side).to_numpy()
            seen_any, seen_conf = set(), set()
            for t in np.flatnonzero(mask):
                if t < 260 or t > n - 2:
                    continue
                if t not in lv_cache:
                    lv_cache[t] = find_levels(df.iloc[:t + 1], float(P["atr"].iloc[t]))
                s = evaluate(df, P, t, side, lv_cache[t])
                if not s or s["plan"]["rr1"] < 2:
                    continue
                key = s["ext_i"]
                for stage_key, seen in (("first", seen_any), ("conf", seen_conf)):
                    if stage_key == "conf" and s["stage"] != "Bekräftelse":
                        continue
                    if key in seen:
                        continue
                    seen.add(key)
                    o = outcome(df, t, side, s["plan"])
                    ot = outcome_trigger(df, t, side, s["plan"])
                    if o and ot:
                        ed = s.get("earn_days")
                        recs.append({"kind": stage_key, "family": fam, "date": df.index[t], "side": side, "stage": s["stage"],
                                     "quality": s["quality"], "with_trend": s["with_trend"], "market": market,
                                     "rr1": s["plan"]["rr1"], "earn_soon": ed is not None and ed <= 5,
                                     **{"c_" + c["key"]: c["ok"] for c in s["checks"]}, **o, **ot})
    return recs


CHECK_NAMES = {"move": "Utsträckt rörelse", "level": "Känd nivå", "osc": "Oscillatorer i extremläge", "div": "Divergens",
               "candle": "Candlemönster", "vol": "Volymtopp", "trap": "Falskt utbrott (Turtle Soup/spring)",
               "test": "Volymen torkar ut efter botten", "rs": "Relativ styrka", "trigger": "Vändningstecken",
               "ptrend": "Stark trend (ADX)", "ma": "Stöd vid 10/20/50-dagars", "rsi2": "RSI 2 extrem (Connors)",
               "dryup": "Volymtorka i rekylen", "market": "Marknaden med", "weekly": "Veckografen bekräftar",
               "sector": "Stark/svag bransch"}


def summarize_setups(recs, min_q=40):
    """Allt utom kvalitetstabellen räknas på setups med kvalitet >= min_q (de som visas som setups)."""
    if not recs:
        return None
    df = pd.DataFrame(recs)
    def stats(d):
        if not len(d):
            return {"n": 0}
        return {"n": int(len(d)), "win": round(100 * (d.res == "Mål 1").mean(), 1),
                "avgR": round(float(d.R.mean()), 2), "medRR": round(float(d.rr1.median()), 2),
                "stopped": round(100 * (d.res == "Ogiltig").mean(), 1)}
    allfirst = df[df.kind == "first"]
    first, conf = allfirst[allfirst.quality >= min_q], df[(df.kind == "conf") & (df.quality >= min_q)]
    out = {"all": stats(first), "conf": stats(conf),
           "bottom": stats(first[first.side > 0]), "top": stats(first[first.side < 0]),
           "with_trend": stats(first[first.with_trend]), "against": stats(first[~first.with_trend]),
           "families": {}, "quality": [], "markets": {}, "checks": []}
    for f, d in first.groupby("family"):
        out["families"][f] = stats(d)
    for lo, hi in ((0, 40), (40, 55), (55, 70), (70, 101)):
        d = allfirst[(allfirst.quality >= lo) & (allfirst.quality < hi)]
        out["quality"].append({"label": f"{lo}–{hi - 1 if hi < 101 else 100}", **stats(d)})
    for m, d in first.groupby("market"):
        out["markets"][m] = stats(d)
    # Vilka kontroller har gjort skillnad? Snitt-R när kontrollen var uppfylld minus när den inte var det.
    for col in [c for c in allfirst.columns if c.startswith("c_")]:
        d = allfirst[allfirst[col].notna()]
        yes, no = d[d[col] == True], d[d[col] == False]
        if len(yes) >= 20 and len(no) >= 20:
            out["checks"].append({"key": col[2:], "name": CHECK_NAMES.get(col[2:], col[2:]),
                                  "n_yes": int(len(yes)), "n_no": int(len(no)),
                                  "win_yes": round(100 * (yes.res == "Mål 1").mean(), 1),
                                  "win_no": round(100 * (no.res == "Mål 1").mean(), 1),
                                  "edge": round(float(yes.R.mean() - no.R.mean()), 2)})
    out["checks"].sort(key=lambda x: -x["edge"])
    return out


# ---------- Datadriven viktning ----------

def _ridge(X, y, ridge):
    mu = X.mean(axis=0)
    Xc = X - mu
    w = np.linalg.solve(Xc.T @ Xc + ridge * len(y) * np.eye(Xc.shape[1]), Xc.T @ (y - y.mean()))
    return w, mu, y.mean()


def fit_models(recs, ridge=0.1, min_each=30):
    """Ridge-regression av utfallet (R) på vilka kontroller som var uppfyllda, en modell per setup-familj.
    Walk-forward: för vart och ett av de senaste åren tränas modellen bara på åren innan och testas på det året.
    Kontroller med färre än 30 fall av ja eller nej tas inte med (för lite data)."""
    if not recs:
        return {}
    df = pd.DataFrame(recs)
    df = df[df.kind == "first"].sort_values("date")
    models = {}
    for fam, d in df.groupby("family"):
        cols = [c for c in d.columns if c.startswith("c_") and d[c].notna().mean() > 0.8
                and (d[c] == True).sum() >= min_each and (d[c] == False).sum() >= min_each]
        if len(d) < 100 or not cols:
            continue
        X = d[cols].fillna(False).astype(float).to_numpy()
        y = d.R.clip(-1, 5).to_numpy()
        yrs = d.date.dt.year.to_numpy()
        test_years = sorted(set(yrs))[-3:]
        preds, actual = [], []
        for Y in test_years:
            tr, te = yrs < Y, yrs == Y
            if tr.sum() < 80 or te.sum() < 10:
                continue
            w, mu, b = _ridge(X[tr], y[tr], ridge)
            preds.append((X[te] - mu) @ w + b)
            actual.append(d.R.to_numpy()[te])
        oos = None
        if preds:
            pr, ac = np.concatenate(preds), np.concatenate(actual)
            if len(pr) >= 30:
                top = pr >= np.quantile(pr, 2 / 3)
                oos = {"n": int(len(pr)), "top_avgR": round(float(ac[top].mean()), 2),
                       "rest_avgR": round(float(ac[~top].mean()), 2), "all_avgR": round(float(ac.mean()), 2),
                       "years": [int(x) for x in test_years]}
        w, mu, b = _ridge(X, y, ridge)
        models[fam] = {"cols": [c[2:] for c in cols], "w": [round(float(x), 3) for x in w],
                       "mu": [float(x) for x in mu], "b": float(b), "oos": oos, "n": int(len(d)),
                       "trusted": bool(oos and oos["top_avgR"] > oos["rest_avgR"] + 0.05)}
    return models


def decide_filters(recs, min_q=40, min_n=30, min_gain=0.05):
    """Slår bara på ett filter om det gav bättre snitt-R per setup på den senaste tredjedelen av historiken
    (data som inte användes för att välja något annat)."""
    out = {}
    if not recs:
        return out
    df = pd.DataFrame(recs)
    df = df[(df.kind == "first") & (df.quality >= min_q)].sort_values("date")
    if len(df) < 3 * min_n:
        return out
    recent = df[df.date >= df.date.quantile(2 / 3)]
    base = recent.R.mean()
    def judge(key, mask, label, desc):
        kept = recent[mask]
        gain = kept.R.mean() - base if len(kept) else 0
        on = len(kept) >= min_n and gain >= min_gain
        out[key] = {"on": bool(on), "label": label, "desc": desc, "base": round(float(base), 2),
                    "with": round(float(kept.R.mean()), 2) if len(kept) else None,
                    "n_with": int(len(kept)), "n_all": int(len(recent)), "gain": round(float(gain), 2)}
    if "c_market" in recent:
        judge("market", recent.c_market.fillna(True).astype(bool), "Marknadsfilter",
              "Bara setups där indexet går åt samma håll (eller vänder samtidigt).")
    judge("earnings", ~recent.earn_soon.astype(bool), "Rapportfilter", "Inga setups med rapport inom 5 handelsdagar.")
    if "c_weekly" in recent:
        judge("weekly", recent.c_weekly.fillna(True).astype(bool), "Veckofilter", "Bara setups där veckografen bekräftar.")
    if "c_sector" in recent:
        judge("sector", recent.c_sector.fillna(True).astype(bool), "Branschfilter", "Bara setups i stark bransch (svag för toppar).")
    # Entry: på stängningen eller på trigger? Jämför snitt-R per setup (ej utlösta = 0 R)
    trig_mean = recent.R_t.mean()
    out["trigger"] = {"on": bool(trig_mean >= base + min_gain), "label": "Entry på trigger",
                      "desc": "Gå in först när priset passerar setup-dagens högsta (lägsta för toppar) inom 3 dagar.",
                      "base": round(float(base), 2), "with": round(float(trig_mean), 2), "n_with": int(recent.trig.sum()),
                      "n_all": int(len(recent)), "gain": round(float(trig_mean - base), 2),
                      "trig_rate": round(100 * float(recent.trig.mean()), 1),
                      "avgR_triggered": round(float(recent[recent.trig].R_t.mean()), 2) if recent.trig.any() else None}
    return out


def predict(setup, models):
    m = models.get(setup.get("family"))
    if not m:
        return None
    ok = {c["key"]: float(c["ok"]) for c in setup["checks"]}
    x = np.array([ok.get(c, 0.0) for c in m["cols"]])
    return round(float((x - np.array(m["mu"])) @ np.array(m["w"]) + m["b"]), 2)

"""Stöd/motstånd, candlemönster och handelsplan."""
import numpy as np
import pandas as pd


# ---------- Stöd och motstånd ----------

def find_levels(df, atr_now, lookback=250, win=5):
    """Hittar pivot-toppar och -bottnar och klustrar dem till nivåer.
    Styrka = antal gånger priset vänt vid nivån + bonus om det skett nyligen."""
    d = df.tail(lookback)
    h, l = d.high.to_numpy(float), d.low.to_numpy(float)
    n = len(d)
    piv = []  # (pris, index, typ)
    for i in range(win, n - win):
        if h[i] == h[i - win:i + win + 1].max():
            piv.append((h[i], i, "H"))
        if l[i] == l[i - win:i + win + 1].min():
            piv.append((l[i], i, "L"))
    if not piv or not np.isfinite(atr_now) or atr_now <= 0:
        return []
    piv.sort(key=lambda x: x[0])
    tol = 0.6 * atr_now
    clusters, cur = [], [piv[0]]
    for p in piv[1:]:
        if p[0] - np.mean([x[0] for x in cur]) <= tol:
            cur.append(p)
        else:
            clusters.append(cur)
            cur = [p]
    clusters.append(cur)

    levels = []
    for cl in clusters:
        price = float(np.mean([x[0] for x in cl]))
        touches = len(cl)
        last = max(x[1] for x in cl)
        recency = 1 - (n - 1 - last) / n  # 1 = alldeles nyss
        strength = touches + 1.5 * recency
        if touches >= 2 or recency > 0.75:
            levels.append({"price": round(price, 6), "touches": touches,
                           "strength": round(strength, 2), "last_bar_ago": int(n - 1 - last)})
    # 52-veckors topp/botten är alltid relevanta
    yh, yl = float(df.high.tail(252).max()), float(df.low.tail(252).min())
    for p, lab in ((yh, "52v-topp"), (yl, "52v-botten")):
        if not any(abs(x["price"] - p) < tol for x in levels):
            levels.append({"price": round(p, 6), "touches": 1, "strength": 2.0, "last_bar_ago": None, "label": lab})
        else:
            for x in levels:
                if abs(x["price"] - p) < tol:
                    x["label"] = lab
    return levels


def split_levels(levels, close, k=3):
    sup = sorted([x for x in levels if x["price"] < close], key=lambda x: -x["price"])
    res = sorted([x for x in levels if x["price"] > close], key=lambda x: x["price"])
    # närmaste k, men hoppa över svaga nivåer om det finns starkare strax bakom
    def pick(lst):
        out = []
        for x in lst:
            if len(out) >= k:
                break
            if x["strength"] >= 2 or not out:
                out.append(x)
        return out
    return pick(sup), pick(res)


# ---------- Candlemönster ----------

PATTERN_INFO = {
    "Hammer": (1, 2, "Lång nedre skugga efter nedgång: säljarna tryckte ner priset men köparna tog tillbaka det."),
    "Inverted hammer": (1, 1, "Lång övre skugga efter nedgång: första tecknet på köpintresse, kräver bekräftelse."),
    "Hanging man": (-1, 1, "Hammarform efter uppgång: säljtryck under dagen, varningssignal."),
    "Shooting star": (-1, 2, "Lång övre skugga efter uppgång: köparna orkade inte hålla de höga nivåerna."),
    "Bullish engulfing": (1, 3, "Grön kropp som helt sväljer gårdagens röda: köparna tog över."),
    "Bearish engulfing": (-1, 3, "Röd kropp som helt sväljer gårdagens gröna: säljarna tog över."),
    "Morning star": (1, 3, "Tre-candle-vändning nedifrån: fall, tvekan, stark grön."),
    "Evening star": (-1, 3, "Tre-candle-vändning uppifrån: uppgång, tvekan, stark röd."),
    "Piercing line": (1, 2, "Öppnar lågt men stänger över mitten av gårdagens röda kropp."),
    "Dark cloud cover": (-1, 2, "Öppnar högt men stänger under mitten av gårdagens gröna kropp."),
    "Three white soldiers": (1, 3, "Tre starka gröna i rad med högre stängningar."),
    "Three black crows": (-1, 3, "Tre starka röda i rad med lägre stängningar."),
    "Bullish harami": (1, 1, "Liten grön inuti gårdagens stora röda: säljtrycket avtar."),
    "Bearish harami": (-1, 1, "Liten röd inuti gårdagens stora gröna: köptrycket avtar."),
    "Bullish marubozu": (1, 2, "Full grön kropp nästan utan skuggor: köparna styrde hela dagen."),
    "Bearish marubozu": (-1, 2, "Full röd kropp nästan utan skuggor: säljarna styrde hela dagen."),
    "Tweezer bottom": (1, 2, "Två candles med samma botten: nivån försvarades två gånger."),
    "Tweezer top": (-1, 2, "Två candles med samma topp: nivån höll emot två gånger."),
    "Dragonfly doji": (1, 1, "Doji med lång nedre skugga: avvisning av lägre priser."),
    "Gravestone doji": (-1, 1, "Doji med lång övre skugga: avvisning av högre priser."),
    "Doji": (0, 1, "Öppning = stängning: obeslutsamhet, ofta före ett riktningsbyte."),
}


def detect_patterns(df, i):
    """Mönster som slutar på bar i."""
    if i < 3:
        return []
    O, H, L, C = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    o, h, l, c = O[i], H[i], L[i], C[i]
    rng = max(h - l, 1e-12)
    body = abs(c - o)
    up_sh, lo_sh = h - max(o, c), min(o, c) - l
    avg_body = np.mean(np.abs(C[max(0, i - 10):i] - O[max(0, i - 10):i])) or body
    downtrend = C[i - 1] < C[max(0, i - 6)]
    uptrend = C[i - 1] > C[max(0, i - 6)]
    green, red = c > o, c < o
    po, pc, ph, pl = O[i - 1], C[i - 1], H[i - 1], L[i - 1]
    pgreen, pred = pc > po, pc < po
    pbody = abs(pc - po)
    found = []

    if body <= 0.1 * rng:
        if lo_sh >= 0.65 * rng:
            found.append("Dragonfly doji")
        elif up_sh >= 0.65 * rng:
            found.append("Gravestone doji")
        else:
            found.append("Doji")
    else:
        if lo_sh >= 2 * body and up_sh <= 0.35 * body:
            found.append("Hammer" if downtrend else ("Hanging man" if uptrend else None))
        if up_sh >= 2 * body and lo_sh <= 0.35 * body:
            found.append("Inverted hammer" if downtrend else ("Shooting star" if uptrend else None))
        if body >= 0.9 * rng and body >= avg_body:
            found.append("Bullish marubozu" if green else "Bearish marubozu")
    if pred and green and c >= po and o <= pc and body > pbody:
        found.append("Bullish engulfing")
    if pgreen and red and c <= po and o >= pc and body > pbody:
        found.append("Bearish engulfing")
    if pred and green and pbody > avg_body and max(o, c) < po and min(o, c) > pc and body < 0.6 * pbody:
        found.append("Bullish harami")
    if pgreen and red and pbody > avg_body and max(o, c) < pc and min(o, c) > po and body < 0.6 * pbody:
        found.append("Bearish harami")
    if pred and green and o < pc and c > (po + pc) / 2 and c < po:
        found.append("Piercing line")
    if pgreen and red and o > pc and c < (po + pc) / 2 and c > po:
        found.append("Dark cloud cover")
    o2, c2 = O[i - 2], C[i - 2]
    b2 = abs(c2 - o2)
    if c2 < o2 and b2 > avg_body and pbody < 0.4 * b2 and green and c > (o2 + c2) / 2:
        found.append("Morning star")
    if c2 > o2 and b2 > avg_body and pbody < 0.4 * b2 and red and c < (o2 + c2) / 2:
        found.append("Evening star")
    last3 = [(O[j], C[j]) for j in (i - 2, i - 1, i)]
    if all(cc > oo for oo, cc in last3) and C[i] > C[i - 1] > C[i - 2] and all(abs(cc - oo) > 0.6 * avg_body for oo, cc in last3):
        found.append("Three white soldiers")
    if all(cc < oo for oo, cc in last3) and C[i] < C[i - 1] < C[i - 2] and all(abs(cc - oo) > 0.6 * avg_body for oo, cc in last3):
        found.append("Three black crows")
    tol = 0.05 * rng
    if downtrend and abs(l - pl) <= tol and pred and green:
        found.append("Tweezer bottom")
    if uptrend and abs(h - ph) <= tol and pgreen and red:
        found.append("Tweezer top")

    out = []
    for name in found:
        if name and name not in [x["name"] for x in out]:
            d, s, desc = PATTERN_INFO[name]
            out.append({"name": name, "dir": d, "strength": s, "desc": desc})
    return out


# ---------- Handelsplan ----------

def trade_plan(close, atr_now, sup, res, direction):
    """Entry vid stängning, stop bortom närmaste nivå, mål vid nästa nivå."""
    if direction == 0 or not np.isfinite(atr_now):
        return None
    if direction > 0:
        stop = sup[0]["price"] - 0.5 * atr_now if sup else close - 2 * atr_now
        if close - stop > 3 * atr_now or close - stop < 0.75 * atr_now:
            stop = close - 2 * atr_now
        targets = [x["price"] for x in res if 1.0 * atr_now <= x["price"] - close <= 6 * atr_now]
        target = targets[0] if targets else close + 3 * atr_now  # ingen nivå inom räckhåll -> 3 ATR
        risk, reward = close - stop, target - close
    else:
        stop = res[0]["price"] + 0.5 * atr_now if res else close + 2 * atr_now
        if stop - close > 3 * atr_now or stop - close < 0.75 * atr_now:
            stop = close + 2 * atr_now
        targets = [x["price"] for x in sup if 1.0 * atr_now <= close - x["price"] <= 6 * atr_now]
        target = targets[0] if targets else close - 3 * atr_now
        risk, reward = stop - close, close - target
    rr = reward / risk if risk > 0 else 0
    return {"entry": close, "stop": stop, "target": target, "rr": round(rr, 2),
            "risk_pct": round(100 * risk / close, 2), "reward_pct": round(100 * reward / close, 2)}

"""Vändningssetups: letar efter en botten eller topp som håller på att bildas JUST NU.

En setup kräver att priset har gjort en färsk swing-botten (eller -topp) de senaste dagarna,
efter en tydlig rörelse in i området, och att priset inte redan har stuckit iväg.
Sedan vägs bevis ihop: nivå, översålt/överköpt, divergens, candlemönster, volym och vändningstecken.
"""
import numpy as np
import pandas as pd

from .indicators import ema, sma, rsi, stoch, atr, wma, adx
from .analysis import find_levels, detect_patterns

def _p(x):
    """Pris i svensk stil."""
    d = 0 if abs(x) >= 1000 else 2 if abs(x) >= 10 else 4
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def _n(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


FRESH_BARS = 5        # swing-punkten måste ligga inom de senaste 5 dagarna
MAX_ESCAPE_ATR = 1.5  # har priset redan gått mer än 1,5 ATR från botten är det för sent
MIN_MOVE_ATR = 3.0    # rörelsen in i området måste vara minst 3 ATR
MIN_RR = 2.0          # första målet måste ge minst 2 gånger risken
MIN_QUALITY = 40      # lägre kvalitet räknas inte som setup
STOP_BUFFER_ATR = 0.5 # ogiltignivån ligger en halv ATR bortom botten/toppen


def prep(df, bench=None, rs_rank=None, sector_rs=None, earnings=None):
    """Räknar alla serier som behövs en gång för hela historiken.
    bench: jämförelseindex (stängningskurser), rs_rank: percentil 0-100 för 6-månadersavkastning mot övriga instrument."""
    o, h, l, c, v = df.open, df.high, df.low, df.close, df.volume.replace(0, np.nan)
    P = {"atr": atr(h, l, c, 14), "ema5": ema(c, 5), "ema20": ema(c, 20), "sma50": sma(c, 50), "sma200": sma(c, 200)}
    P["rsi"] = rsi(c, 14)
    r7, r2 = rsi(c, 7), rsi(c, 2)
    k, d = stoch(h, l, c)
    P["k"], P["d"] = k, d
    macd = ema(c, 12) - ema(c, 26)
    P["hist"] = macd - ema(macd, 9)
    tp = (h + l + c) / 3
    cci = (tp - sma(tp, 20)) / (0.015 * tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True))
    wr = -100 * (h.rolling(14).max() - c) / (h.rolling(14).max() - l.rolling(14).min()).replace(0, np.nan)
    rmf = tp * v
    pos = rmf.where(tp > tp.shift(), 0).rolling(14).sum()
    neg = rmf.where(tp < tp.shift(), 0).rolling(14).sum()
    P["mfi"] = 100 - 100 / (1 + pos / neg.replace(0, np.nan))
    mid, sd = sma(c, 20), c.rolling(20).std()
    pb = (c - (mid - 2 * sd)) / (4 * sd).replace(0, np.nan)
    z = (c - mid) / sd.replace(0, np.nan)
    rr = P["rsi"]
    srsi = 100 * (rr - rr.rolling(14).min()) / (rr.rolling(14).max() - rr.rolling(14).min()).replace(0, np.nan)
    dd = c.diff()
    cmo = 100 * (dd.clip(lower=0).rolling(14).sum() - (-dd.clip(upper=0)).rolling(14).sum()) / dd.abs().rolling(14).sum()
    bp = c - pd.concat([l, c.shift()], axis=1).min(axis=1)
    trr = pd.concat([h, c.shift()], axis=1).max(axis=1) - pd.concat([l, c.shift()], axis=1).min(axis=1)
    uo = 100 * (4 * bp.rolling(7).sum() / trr.rolling(7).sum() + 2 * bp.rolling(14).sum() / trr.rolling(14).sum()
                + bp.rolling(28).sum() / trr.rolling(28).sum()) / 7
    # Oscillatorer i extremläge (översålt, överköpt)
    P["os"] = pd.DataFrame({
        "RSI 14 < 30": rr < 30, "RSI 7 < 25": r7 < 25, "RSI 2 < 10": r2 < 10, "Stochastic < 20": k < 20,
        "Stoch RSI < 10": srsi < 10, "CCI < -100": cci < -100, "Williams %R < -80": wr < -80,
        "MFI < 20": P["mfi"] < 20, "Under nedre Bollinger": pb < 0, "Z-score < -2": z < -2,
        "Ultimate Osc < 30": uo < 30, "CMO < -50": cmo < -50})
    P["ob"] = pd.DataFrame({
        "RSI 14 > 70": rr > 70, "RSI 7 > 75": r7 > 75, "RSI 2 > 90": r2 > 90, "Stochastic > 80": k > 80,
        "Stoch RSI > 90": srsi > 90, "CCI > 100": cci > 100, "Williams %R > -20": wr > -20,
        "MFI > 80": P["mfi"] > 80, "Över övre Bollinger": pb > 1, "Z-score > 2": z > 2,
        "Ultimate Osc > 70": uo > 70, "CMO > 50": cmo > 50})
    P["obv"] = (np.sign(c.diff()).fillna(0) * v.fillna(0)).cumsum()
    P["relv"] = v / sma(v, 20)
    P["vavg20"] = sma(v, 20)
    P["rsi2"] = r2
    P["sma10"] = sma(c, 10)
    P["adx"] = adx(h, l, c)[0]
    P["low20"] = l.rolling(20).min()
    P["high20"] = h.rolling(20).max()
    if bench is not None:
        b = bench.reindex(df.index).ffill()
        P["rel20"] = 100 * (c.pct_change(20) - b.pct_change(20))
    else:
        P["rel20"] = pd.Series(np.nan, index=df.index)
    P["rs_rank"] = rs_rank.reindex(df.index).ffill() if rs_rank is not None else pd.Series(np.nan, index=df.index)

    # Marknadsregim: hur mår jämförelseindexet?
    P["has_mkt"] = bench is not None
    if bench is not None:
        b = bench.reindex(df.index).ffill()
        b50, br2 = sma(b, 50), rsi(b, 2)
        P["mkt_up"] = b > b50
        P["mkt_bottoming"] = (b.rolling(5).min() <= b.rolling(20).min() + 1e-12) & (br2.rolling(5).min() < 10)
        P["mkt_topping"] = (b.rolling(5).max() >= b.rolling(20).max() - 1e-12) & (br2.rolling(5).max() > 90)
        P["mkt_vs50"] = 100 * (b / b50 - 1)

    # Veckograf (senast avslutade vecka, så att inget läcker från framtiden)
    wk = df.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    wr = rsi(wk.close, 14)
    w10, w30 = sma(wk.close, 10), sma(wk.close, 30)
    to_daily = lambda x: x.shift(1).reindex(df.index, method="ffill")
    P["w_rsi"] = to_daily(wr)
    P["w_up"] = to_daily((wk.close > w10) & (w10 > w30)).astype(float)
    P["w_down"] = to_daily((wk.close < w10) & (w10 < w30)).astype(float)
    P["wk"] = wk
    P["wk_atr"] = atr(wk.high, wk.low, wk.close, 14)

    # Sektorns relativa styrka och dagar till nästa rapport
    P["sector_rs"] = sector_rs.reindex(df.index).ffill() if sector_rs is not None else pd.Series(np.nan, index=df.index)
    if earnings:
        ed = np.array(sorted({pd.Timestamp(x).normalize() for x in earnings}), dtype="datetime64[D]")
        days = df.index.values.astype("datetime64[D]")
        pos = np.searchsorted(ed, days)
        nxt = np.where(pos < len(ed), ed[np.minimum(pos, len(ed) - 1)], np.datetime64("NaT"))
        cnt = np.full(len(days), np.nan)
        ok = ~np.isnat(nxt)
        cnt[ok] = np.busday_count(days[ok], nxt[ok])
        P["earn_days"] = pd.Series(cnt, index=df.index)
    else:
        P["earn_days"] = pd.Series(np.nan, index=df.index)
    return P


def _weekly_levels(P, t_date):
    """Nivåer i veckografen fram till förra veckan."""
    wk = P["wk"]
    past = wk[wk.index < t_date - pd.Timedelta(days=t_date.weekday() + 1)]
    cache = P.setdefault("_wl", {})
    key = len(past)
    if key not in cache:
        a = P["wk_atr"].reindex(past.index).iloc[-1] if len(past) else np.nan
        cache[key] = (find_levels(past, float(a), lookback=260, win=3) if len(past) > 60 and np.isfinite(a) else [], a)
    return cache[key]


def context_checks(P, df, t, side, ext, chk, family):
    """Marknad, veckograf och sektor: gemensamt för båda setup-familjerna."""
    up = side > 0
    if P.get("has_mkt"):
        mu, mb, mt = bool(P["mkt_up"].iloc[t]), bool(P["mkt_bottoming"].iloc[t]), bool(P["mkt_topping"].iloc[t])
        v50 = P["mkt_vs50"].iloc[t]
        if up:
            ok = mu or (mb and family == "reversal")
            txt = (f"Index ligger {_n(abs(v50))} % {'över' if v50 > 0 else 'under'} sitt 50-dagars"
                   + (" och bottnar samtidigt." if mb else "." if mu else ": marknaden faller, bottnar i enskilda aktier håller sämre."))
        else:
            ok = (not mu) or (mt and family == "reversal")
            txt = (f"Index ligger {_n(abs(v50))} % {'över' if v50 > 0 else 'under'} sitt 50-dagars"
                   + (" och toppar samtidigt." if mt else "." if not mu else ": marknaden stiger, toppar i enskilda aktier håller sämre."))
        chk("market", ok, 10, txt, mx=10, src="O'Neil (följ marknadens riktning)")
    # Veckograf
    if family == "pullback":
        w_ok = bool(P["w_up"].iloc[t]) if up else bool(P["w_down"].iloc[t])
        chk("weekly", w_ok, 8, (f"Veckografen: {'upptrend' if up else 'nedtrend'} (kurs {'över' if up else 'under'} 10-veckors som ligger {'över' if up else 'under'} 30-veckors)." if w_ok
                                else "Veckografen bekräftar inte trenden."), mx=8, src="Weinstein (stadieanalys, 30-veckors)")
    else:
        wl, wa = _weekly_levels(P, df.index[t])
        wrsi = P["w_rsi"].iloc[t]
        near = [x for x in wl if np.isfinite(wa) and abs(x["price"] - ext) <= 0.5 * wa and x["touches"] >= 2]
        rsi_ok = np.isfinite(wrsi) and (wrsi <= 40 if up else wrsi >= 60)
        w_ok = bool(near) or rsi_ok
        parts = []
        if near: parts.append(f"{'stöd' if up else 'motstånd'} {_p(near[0]['price'])} i veckografen ({near[0]['touches']} vändningar)")
        if np.isfinite(wrsi): parts.append(f"vecko-RSI {wrsi:.0f}")
        chk("weekly", w_ok, 8, ("Veckografen: " + ", ".join(parts) + ("." if w_ok else ", inget extremläge och ingen veckonivå.")) if parts else "Ingen veckodata.",
            mx=8, src="Flera tidsramar")
    sr = P["sector_rs"].iloc[t]
    if np.isfinite(sr):
        ok = sr >= 55 if up else sr <= 45
        chk("sector", ok, 6, f"Branschens snitt-RS är {sr:.0f} av 100: {'stark' if sr >= 55 else 'svag' if sr <= 45 else 'neutral'} bransch.",
            mx=6, src="O'Neil (branschen står för en stor del av rörelsen)")


def add_trigger(plan, side, H, L, t, a):
    """Entry på bekräftelse: köpstopp strax över setup-dagens högsta (säljstopp under lägsta)."""
    trig = H[t] + 0.02 * a if side > 0 else L[t] - 0.02 * a
    risk = abs(trig - plan["invalid"])
    plan["trigger"] = float(trig)
    plan["trig_pct"] = round(100 * (trig / plan["price"] - 1), 2)
    plan["rr_trig"] = round(abs(plan["t1"] - trig) / risk, 2) if risk and (plan["t1"] - trig) * side > 0 else 0.0
    return plan


def _pivots(arr, win, lows=True):
    """Index för pivot-bottnar (eller toppar) med win staplar på varje sida."""
    out = []
    for j in range(win, len(arr) - win):
        seg = arr[j - win:j + win + 1]
        if (lows and arr[j] == seg.min()) or (not lows and arr[j] == seg.max()):
            out.append(j)
    return out


def candidate_mask(df, P, side):
    """Snabbt förfilter (vektoriserat) för backtestet: dagar där en setup alls är möjlig."""
    a = P["atr"]
    if side > 0:
        ext = df.low.rolling(20).min()
        fresh = df.low.rolling(FRESH_BARS).min() <= ext + 1e-12
        escape = (df.close - df.low.rolling(FRESH_BARS).min()) / a
        move = (df.high.rolling(30).max() - df.low.rolling(FRESH_BARS).min()) / a
        extreme = P["os"].rolling(FRESH_BARS).max().sum(axis=1)
    else:
        ext = df.high.rolling(20).max()
        fresh = df.high.rolling(FRESH_BARS).max() >= ext - 1e-12
        escape = (df.high.rolling(FRESH_BARS).max() - df.close) / a
        move = (df.high.rolling(FRESH_BARS).max() - df.low.rolling(30).min()) / a
        extreme = P["ob"].rolling(FRESH_BARS).max().sum(axis=1)
    return (fresh & (escape <= MAX_ESCAPE_ATR) & (move >= MIN_MOVE_ATR) & (extreme >= 2)).fillna(False)


def evaluate(df, P, t, side, levels=None):
    """Bedömer en möjlig botten (side=+1) eller topp (side=-1) på dag t. Returnerar dict eller None."""
    if t < 260:
        return None
    H, L, C = df.high.to_numpy(float), df.low.to_numpy(float), df.close.to_numpy(float)
    a = float(P["atr"].iloc[t])
    if not np.isfinite(a) or a <= 0:
        return None
    close = C[t]
    look = 20
    if side > 0:
        win = L[t - look + 1:t + 1]
        i_ext = t - look + 1 + int(np.argmin(win))
        ext = L[i_ext]
        escape = (close - ext) / a
        start = max(0, i_ext - 30)
        move_from = H[start:i_ext + 1].max()
        move_atr = (move_from - ext) / a
    else:
        win = H[t - look + 1:t + 1]
        i_ext = t - look + 1 + int(np.argmax(win))
        ext = H[i_ext]
        escape = (ext - close) / a
        start = max(0, i_ext - 30)
        move_from = L[start:i_ext + 1].min()
        move_atr = (ext - move_from) / a
    age = t - i_ext
    if age >= FRESH_BARS or escape > MAX_ESCAPE_ATR or move_atr < MIN_MOVE_ATR:
        return None

    checks, score, maxp = [], 0.0, 0.0
    def chk(key, ok, pts, text, mx=None, src=None):
        nonlocal score, maxp
        checks.append({"key": key, "ok": bool(ok), "pts": round(pts if ok else 0, 1), "text": text, "src": src})
        maxp += mx if mx is not None else pts
        if ok:
            score += pts

    # 1. Rörelsen in i området (utmattning)
    pct = 100 * (ext / move_from - 1)
    chk("move", True, min(10, 4 + 2 * (move_atr - MIN_MOVE_ATR)),
        f"{'Fall' if side > 0 else 'Uppgång'} på {_n(abs(pct))} % ({_n(move_atr)} ATR) in i {'botten' if side > 0 else 'toppen'} "
        f"på {i_ext - start} dagar.", mx=10)

    # 2. Nivå: träffar en känd stöd-/motståndsnivå, 200-dagars eller 52-veckorsnivå
    if levels is None:
        levels = find_levels(df.iloc[:t + 1], a)
    # Nivån måste vara äldre än den här swingen (en ny 52-veckorsbotten är inget stöd)
    near = [x for x in levels if abs(x["price"] - ext) <= 0.8 * a
            and ((x.get("last_bar_ago") or 0) > age + 3 or (x.get("last_bar_ago") is None and abs(x["price"] - ext) > 0.05 * a))]
    lvl = max(near, key=lambda x: x["strength"]) if near else None
    s200 = P["sma200"].iloc[t]
    near200 = np.isfinite(s200) and abs(ext - s200) <= 0.8 * a
    if lvl:
        chk("level", True, min(20, 8 + 3 * lvl["touches"]),
            f"{'Botten' if side > 0 else 'Toppen'} ligger vid {'stöd' if side > 0 else 'motstånd'} {_p(lvl['price'])} "
            f"som vänt {lvl['touches']} gånger tidigare{(' (' + lvl['label'] + ')') if lvl.get('label') else ''}.", mx=20)
    elif near200:
        chk("level", True, 12, f"{'Botten' if side > 0 else 'Toppen'} ligger på 200-dagars medelvärdet ({_p(s200)}).", mx=20)
    else:
        chk("level", False, 20, "Ingen tidigare nivå där priset vänt. Vändningen saknar stöd i historiken.")

    # 3. Oscillatorer i extremläge runt swing-punkten
    ext_df = (P["os"] if side > 0 else P["ob"]).iloc[max(0, i_ext - 2):t + 1].any()
    hit = [k for k, vv in ext_df.items() if vv]
    n_tot = len(ext_df)
    chk("osc", len(hit) >= 3, min(15, 3 + 1.5 * len(hit)),
        f"{len(hit)} av {n_tot} oscillatorer {'översålda' if side > 0 else 'överköpta'}" + (f": {', '.join(hit[:5])}{'…' if len(hit) > 5 else ''}." if hit else "."), mx=15)

    # 4. Divergens: priset gör ny botten/topp men indikatorn gör det inte
    piv = _pivots(L[:t + 1] if side > 0 else H[:t + 1], 3, lows=side > 0)
    prev = [j for j in piv if i_ext - 60 <= j <= i_ext - 5 and ((L[j] > ext) if side > 0 else (H[j] < ext))]
    divs, div_info = [], None
    if prev:
        j = prev[-1]
        for name, ser in (("RSI", P["rsi"]), ("MACD-histogram", P["hist"]), ("OBV", P["obv"]), ("MFI", P["mfi"])):
            x_now = ser.iloc[max(0, i_ext - 1):i_ext + 2].min() if side > 0 else ser.iloc[max(0, i_ext - 1):i_ext + 2].max()
            x_prev = ser.iloc[j]
            if np.isfinite(x_now) and np.isfinite(x_prev):
                if (side > 0 and x_now > x_prev) or (side < 0 and x_now < x_prev):
                    divs.append(name)
        div_info = {"prev_i": j, "prev_price": float(L[j] if side > 0 else H[j]),
                    "prev_rsi": float(P["rsi"].iloc[j]), "now_rsi": float(P["rsi"].iloc[i_ext]),
                    "rsi_div": "RSI" in divs}
    if divs:
        div_txt = (f"Positiv divergens i {', '.join(divs)}: priset gjorde lägre botten men indikatorn gjorde det inte. Säljtrycket avtar."
                   if side > 0 else
                   f"Negativ divergens i {', '.join(divs)}: priset gjorde högre topp men indikatorn gjorde det inte. Köptrycket avtar.")
    else:
        div_txt = "Ingen divergens mot föregående " + ("botten." if side > 0 else "topp.")
    chk("div", len(divs) >= 1, 8 + 6 * min(len(divs), 2), div_txt, mx=20)

    # 5. Candlemönster för vändning, från swing-punkten fram till idag
    pats = []
    for j in range(max(i_ext - 1, 0), t + 1):
        for p in detect_patterns(df, j):
            if p["dir"] == side:
                pats.append({**p, "date": df.index[j].strftime("%Y-%m-%d")})
    best = max(pats, key=lambda p: p["strength"]) if pats else None
    chk("candle", best is not None, {1: 5, 2: 10, 3: 15}.get(best["strength"], 0) if best else 15,
        f"{best['name']} ({best['date']}). {best['desc']}" if best else "Inget vändningsmönster i candlarna än.", mx=15)

    # 6. Volym: kapitulation (volymtopp vid botten) eller klimax vid toppen
    rv = P["relv"].iloc[max(0, i_ext - 1):i_ext + 2].max()
    chk("vol", np.isfinite(rv) and rv >= 1.8, 5,
        f"Volymen var {_n(rv)} gånger snittet vid {'botten: tecken på kapitulation' if side > 0 else 'toppen: tecken på klimax'}." if np.isfinite(rv) and rv >= 1.8
        else "Ingen tydlig volymtopp vid " + ("botten." if side > 0 else "toppen."))

    V = df.volume.to_numpy(float)
    lo20, hi20 = P["low20"].to_numpy(), P["high20"].to_numpy()
    # 7. Falskt utbrott (Raschke/Connors "Turtle Soup", Wyckoff "spring"/"upthrust"):
    #    priset bröt förbi en tidigare 20-dagarsbotten (minst 4 dagar gammal) eller en nivå, men stängde tillbaka innanför.
    trap = None
    for j in range(max(i_ext - 1, 21), t + 1):
        if side > 0:
            prev_lo = lo20[j - 1]
            prev_i = j - 20 + int(np.argmin(L[j - 20:j]))
            if L[j] < prev_lo and j - prev_i >= 4 and C[j:t + 1].max() > prev_lo:
                trap = (prev_lo, df.index[prev_i].strftime("%Y-%m-%d"), "20-dagarsbotten")
            elif lvl and L[j] < lvl["price"] - 0.1 * a and C[j:t + 1].max() > lvl["price"]:
                trap = (lvl["price"], None, "stödet")
        else:
            prev_hi = hi20[j - 1]
            prev_i = j - 20 + int(np.argmax(H[j - 20:j]))
            if H[j] > prev_hi and j - prev_i >= 4 and C[j:t + 1].min() < prev_hi:
                trap = (prev_hi, df.index[prev_i].strftime("%Y-%m-%d"), "20-dagarstopp")
            elif lvl and H[j] > lvl["price"] + 0.1 * a and C[j:t + 1].min() < lvl["price"]:
                trap = (lvl["price"], None, "motståndet")
        if trap:
            break
    if trap:
        trap_txt = (f"Priset gick {'under' if side > 0 else 'över'} {trap[2]} {_p(trap[0])}{' från ' + trap[1] if trap[1] else ''} "
                    f"men stängde tillbaka {'över' if side > 0 else 'under'}. De som {'sålde' if side > 0 else 'köpte'} på brottet sitter fast.")
    else:
        trap_txt = f"Inget falskt {'brott under en tidigare botten' if side > 0 else 'brott över en tidigare topp'}."
    chk("trap", trap is not None, 15, trap_txt, mx=15, src="Raschke & Connors (Turtle Soup), Wyckoff (spring)")

    # 8. Test på lägre volym (Wyckoff, Minervini): efter botten/toppen torkar volymen ut
    vt = V[i_ext + 1:t + 1] if t > i_ext else np.array([])
    v_ext = V[max(0, i_ext - 1):i_ext + 1].max()
    vavg = float(P["vavg20"].iloc[t]) if np.isfinite(P["vavg20"].iloc[t]) else np.nan
    dry = len(vt) > 0 and np.isfinite(vavg) and vt[-1] < 0.8 * v_ext and vt[-1] < vavg
    chk("test", dry, 6,
        f"Volymen har torkat ut efter {'botten' if side > 0 else 'toppen'} ({_n(vt[-1] / vavg if vavg else 0)} gånger snittet): få {'säljare' if side > 0 else 'köpare'} kvar." if dry
        else ("För tidigt för att se om volymen torkar ut." if len(vt) == 0 else "Volymen har inte torkat ut efter " + ("botten." if side > 0 else "toppen.")),
        mx=6, src="Wyckoff (test), Minervini (volume dry-up)")

    # 9. Relativ styrka (Minervini, O'Neil, Kullamägi): höll aktien emot bättre än index?
    rel, rk = P["rel20"].iloc[t], P["rs_rank"].iloc[t]
    if np.isfinite(rel) or np.isfinite(rk):
        rs_ok = (side > 0 and ((np.isfinite(rel) and rel > 2) or (np.isfinite(rk) and rk >= 70))) or \
                (side < 0 and ((np.isfinite(rel) and rel < -2) or (np.isfinite(rk) and rk <= 30)))
        parts = []
        if np.isfinite(rel): parts.append(f"{_n(abs(rel))} procentenheter {'bättre' if rel > 0 else 'sämre'} än index senaste 20 dagarna")
        if np.isfinite(rk): parts.append(f"RS-rank {rk:.0f} av 100 (6 mån mot övriga instrument)")
        chk("rs", rs_ok, 8, ("Relativ styrka: " if side > 0 else "Relativ svaghet: ") + ", ".join(parts) + ".",
            mx=8, src="Minervini, O'Neil, Kullamägi")

    context_checks(P, df, t, side, ext, chk, "reversal")

    # 10. Vändningstecken de senaste dagarna (bekräftelse)
    trig = []
    k, d, rs, hist, e5 = P["k"], P["d"], P["rsi"], P["hist"], P["ema5"]
    if side > 0:
        if t > i_ext and C[t] > H[i_ext]: trig.append("stängt över bottendagens högsta")
        if C[t] > e5.iloc[t] and C[t - 1] <= e5.iloc[t - 1]: trig.append("stängt över EMA 5")
        if any((k.iloc[x] > d.iloc[x]) and (k.iloc[x - 1] <= d.iloc[x - 1]) and k.iloc[x - 1] < 30 for x in range(t - 1, t + 1)): trig.append("Stochastic korsat upp från översålt")
        if any(rs.iloc[x] > 30 >= rs.iloc[x - 1] for x in range(t - 2, t + 1)): trig.append("RSI tillbaka över 30")
        if hist.iloc[t] > hist.iloc[t - 1] > hist.iloc[t - 2]: trig.append("MACD-histogrammet stiger")
    else:
        if t > i_ext and C[t] < L[i_ext]: trig.append("stängt under toppdagens lägsta")
        if C[t] < e5.iloc[t] and C[t - 1] >= e5.iloc[t - 1]: trig.append("stängt under EMA 5")
        if any((k.iloc[x] < d.iloc[x]) and (k.iloc[x - 1] >= d.iloc[x - 1]) and k.iloc[x - 1] > 70 for x in range(t - 1, t + 1)): trig.append("Stochastic korsat ner från överköpt")
        if any(rs.iloc[x] < 70 <= rs.iloc[x - 1] for x in range(t - 2, t + 1)): trig.append("RSI tillbaka under 70")
        if hist.iloc[t] < hist.iloc[t - 1] < hist.iloc[t - 2]: trig.append("MACD-histogrammet faller")
    chk("trigger", len(trig) >= 1, 5 if len(trig) == 1 else 10,
        ("Vändningstecken: " + ", ".join(trig) + ".") if trig else "Inga vändningstecken än. Priset har inte börjat vända.", mx=10)

    # Kontext: med eller mot den långa trenden
    with_trend = np.isfinite(s200) and ((close > s200) if side > 0 else (close < s200))
    ctx = (("Rekyl i en långsiktig upptrend (över 200-dagars): högre kvalitet." if side > 0 else
            "Studs i en långsiktig nedtrend (under 200-dagars): högre kvalitet.") if with_trend else
           ("Mot den långa trenden (under 200-dagars): fallande kniv-risk, kräv bekräftelse." if side > 0 else
            "Mot den långa trenden (över 200-dagars): toppar i upptrend håller sällan, kräv bekräftelse."))
    score += 5 if with_trend else -5

    # Nivåer att bevaka
    inv = ext - STOP_BUFFER_ATR * a if side > 0 else ext + STOP_BUFFER_ATR * a
    risk = abs(close - inv)
    # Mål = riktiga nivåer (tidigare vändningar) och 50-dagars. EMA 20 visas bara som delmål.
    lv_prices = [x["price"] for x in levels if x["touches"] >= 2 or x.get("label")]
    s50 = P["sma50"].iloc[t]
    pool = lv_prices + ([float(s50)] if np.isfinite(s50) else [])
    if side > 0:
        cands = sorted({p_ for p_ in pool if p_ > close + 1.0 * a})
    else:
        cands = sorted({p_ for p_ in pool if p_ < close - 1.0 * a}, reverse=True)
    e20 = float(P["ema20"].iloc[t])
    mid = e20 if np.isfinite(e20) and (e20 - close) * side > 0.3 * a else None
    t1 = cands[0] if cands else close + side * 2 * a
    t2 = cands[1] if len(cands) > 1 else close + side * 4 * a
    rr1, rr2 = abs(t1 - close) / risk if risk else 0, abs(t2 - close) / risk if risk else 0

    stage = "Bekräftelse" if trig else "Bildas"
    # Om priset redan dragit iväg: vilket pris ger vinst/risk 2 mot mål 1?
    better = (t1 + MIN_RR * inv) / (1 + MIN_RR)
    better_entry = float(better) if rr1 < MIN_RR and (better - inv) * side > 0.25 * a else None
    quality = 100 * score / maxp if maxp else 0
    return {"family": "reversal", "side": side, "type": "Möjlig botten" if side > 0 else "Möjlig topp", "stage": stage,
            "quality": round(max(0, min(100, quality)), 0), "checks": checks, "context": ctx, "with_trend": bool(with_trend),
            "ext_i": i_ext, "ext_price": float(ext), "ext_age": int(age), "escape_atr": round(escape, 2),
            "move_pct": round(pct, 1), "level": lvl, "divergence": divs, "div_info": div_info,
            "patterns": pats, "triggers": trig,
            "plan": {"price": float(close), "invalid": float(inv), "t1": float(t1), "t2": float(t2),
                     "risk_pct": round(100 * risk / close, 2), "t1_pct": round(100 * (t1 / close - 1), 2),
                     "t2_pct": round(100 * (t2 / close - 1), 2), "rr1": round(rr1, 2), "rr2": round(rr2, 2), "better_entry": better_entry,
                     "ema20": mid},
            "earn_days": None if not np.isfinite(P["earn_days"].iloc[t]) else int(P["earn_days"].iloc[t]),
            "valid": rr1 >= MIN_RR and quality >= MIN_QUALITY}


# ---------- Rekyl i stark trend (Raschke "Holy Grail", Connors RSI 2, Kullamägi/Minervini) ----------

def pullback_mask(df, P, side):
    """Förfilter: stark trend och priset har just rekylerat ner till ett glidande medelvärde."""
    a, c = P["atr"], df.close
    if side > 0:
        trend = (c > P["sma200"]) & (P["sma50"] > P["sma200"]) & (P["adx"] >= 25)
        touch = (df.low.rolling(3).min() <= P["ema20"] + 0.3 * a)
        recent_high = df.high.rolling(30).max() >= df.high.rolling(60).max()
        hold = c >= P["sma50"] - 0.5 * a
    else:
        trend = (c < P["sma200"]) & (P["sma50"] < P["sma200"]) & (P["adx"] >= 25)
        touch = (df.high.rolling(3).max() >= P["ema20"] - 0.3 * a)
        recent_high = df.low.rolling(30).min() <= df.low.rolling(60).min()
        hold = c <= P["sma50"] + 0.5 * a
    return (trend & touch & recent_high & hold).fillna(False)


def evaluate_pullback(df, P, t, side, levels=None):
    """Rekyl ner till 10/20/50-dagars i en stark upptrend (eller studs upp i en stark nedtrend)."""
    if t < 260:
        return None
    H, L, C, V = (df[k].to_numpy(float) for k in ("high", "low", "close", "volume"))
    a = float(P["atr"].iloc[t])
    if not np.isfinite(a) or a <= 0:
        return None
    close = C[t]
    s200, s50, e20, s10 = (float(P[k].iloc[t]) for k in ("sma200", "sma50", "ema20", "sma10"))
    adx_now = float(P["adx"].iloc[t])
    if not all(np.isfinite(x) for x in (s200, s50, e20, s10, adx_now)) or adx_now < 25:
        return None
    if side > 0:
        if not (close > s200 and s50 > s200 and close >= s50 - 0.5 * a):
            return None
        i_ext = t - 2 + int(np.argmin(L[t - 2:t + 1]))
        ext = L[i_ext]
        i_hi = t - 30 + int(np.argmax(H[t - 30:t + 1]))
        swing = H[i_hi]
        if H[t - 60:t + 1].max() > swing or ext > e20 + 0.3 * a:
            return None
        escape = (close - ext) / a
    else:
        if not (close < s200 and s50 < s200 and close <= s50 + 0.5 * a):
            return None
        i_ext = t - 2 + int(np.argmax(H[t - 2:t + 1]))
        ext = H[i_ext]
        i_hi = t - 30 + int(np.argmin(L[t - 30:t + 1]))
        swing = L[i_hi]
        if L[t - 60:t + 1].min() < swing or ext < e20 - 0.3 * a:
            return None
        escape = (ext - close) / a
    if escape > MAX_ESCAPE_ATR or i_hi >= i_ext:
        return None

    checks, score, maxp = [], 0.0, 0.0
    def chk(key, ok, pts, text, mx=None, src=None):
        nonlocal score, maxp
        checks.append({"key": key, "ok": bool(ok), "pts": round(pts if ok else 0, 1), "text": text, "src": src})
        maxp += mx if mx is not None else pts
        if ok:
            score += pts

    up = side > 0
    depth = abs(swing - ext) / a
    chk("ptrend", True, min(15, 5 + (adx_now - 25) / 2),
        f"Stark {'upptrend' if up else 'nedtrend'}: ADX {adx_now:.0f}, 50-dagars {'över' if up else 'under'} 200-dagars. "
        f"Rekylen från {'toppen' if up else 'botten'} {_p(swing)} är {_n(depth)} ATR ({_n(abs(100 * (ext / swing - 1)))} %).",
        mx=15, src="Raschke (Holy Grail: ADX > 30, rekyl till 20 EMA)")

    rk, rel = P["rs_rank"].iloc[t], P["rel20"].iloc[t]
    if np.isfinite(rk):
        ok = rk >= 70 if up else rk <= 30
        chk("rs", ok, 15, f"RS-rank {rk:.0f} av 100: {'en ledare' if rk >= 80 else 'bättre än de flesta' if rk >= 70 else 'svagare än de flesta' if rk <= 30 else 'mittfältet'} på 6 månader."
            + (f" {_n(abs(rel))} procentenheter {'bättre' if rel > 0 else 'sämre'} än index senaste 20 dagarna." if np.isfinite(rel) else ""),
            mx=15, src="Minervini (RS ≥ 70), O'Neil, Kullamägi (topp 7 %)")

    # Vilket medelvärde rekylen hittade stöd vid (Kullamägi: 10/20/50)
    mas = [("10-dagars", s10), ("EMA 20", e20), ("50-dagars", s50)]
    hit_ma = [n for n, m in mas if abs(ext - m) <= 0.4 * a or (up and L[i_ext] <= m <= C[t]) or (not up and H[i_ext] >= m >= C[t])]
    chk("ma", bool(hit_ma), 15, (f"Rekylen hittade {'stöd' if up else 'motstånd'} vid {', '.join(hit_ma)} och stängde {'ovanför' if up else 'under'}."
                                 if hit_ma else "Rekylen har inte nått ett glidande medelvärde tydligt."),
        mx=15, src="Kullamägi (10/20/50-dagars), Raschke (20 EMA)")

    r2 = P["rsi2"].iloc[max(0, t - 2):t + 1]
    r2x = r2.min() if up else r2.max()
    ok = (r2x < 10) if up else (r2x > 90)
    chk("rsi2", ok, 15, f"RSI 2 nådde {r2x:.0f} {'(under 10: kortsiktigt översålt i upptrend)' if up and ok else '(över 90: kortsiktigt överköpt i nedtrend)' if ok else '(inte extremt)'}.",
        mx=15, src="Connors (RSI 2 < 10 över 200-dagars)")

    v_pb = V[max(0, i_hi + 1):t + 1]
    v_adv = V[max(0, i_hi - 15):i_hi + 1]
    dry = len(v_pb) > 0 and len(v_adv) > 0 and v_pb.mean() < 0.8 * v_adv.mean()
    chk("dryup", dry, 10, f"Volymen under rekylen är {_n(100 * v_pb.mean() / v_adv.mean(), 0) if len(v_adv) and v_adv.mean() else '–'} % av volymen i {'uppgången' if up else 'nedgången'} före: "
        + ("säljtrycket är svagt." if up and dry else "köptrycket är svagt." if dry else "ingen tydlig uttorkning."),
        mx=10, src="Minervini (volume dry-up), Wyckoff")

    if levels is None:
        levels = find_levels(df.iloc[:t + 1], a)
    near = [x for x in levels if abs(x["price"] - ext) <= 0.6 * a and (x.get("last_bar_ago") or 0) > 3 and x["touches"] >= 2]
    lvl = max(near, key=lambda x: x["strength"]) if near else None
    chk("level", lvl is not None, 10, f"Rekylen möter en gammal nivå {_p(lvl['price'])} ({lvl['touches']} vändningar), gammalt {'motstånd blir stöd' if up else 'stöd blir motstånd'}." if lvl
        else "Ingen äldre nivå i rekylområdet.", mx=10)

    context_checks(P, df, t, side, ext, chk, "pullback")

    pats = []
    for j in range(max(i_ext - 1, 0), t + 1):
        for p in detect_patterns(df, j):
            if p["dir"] == side:
                pats.append({**p, "date": df.index[j].strftime("%Y-%m-%d")})
    best = max(pats, key=lambda p: p["strength"]) if pats else None
    chk("candle", best is not None, {1: 4, 2: 7, 3: 10}.get(best["strength"], 0) if best else 10,
        f"{best['name']} ({best['date']}). {best['desc']}" if best else "Inget vändningsmönster i candlarna än.", mx=10)

    trig = []
    if up:
        if t > i_ext and C[t] > H[i_ext]: trig.append("stängt över rekyldagens högsta")
        if C[t] > H[t - 1]: trig.append("stängt över gårdagens högsta")
        if P["rsi2"].iloc[t] > 30 and P["rsi2"].iloc[t - 1] < 10: trig.append("RSI 2 har vänt upp")
    else:
        if t > i_ext and C[t] < L[i_ext]: trig.append("stängt under studsdagens lägsta")
        if C[t] < L[t - 1]: trig.append("stängt under gårdagens lägsta")
        if P["rsi2"].iloc[t] < 70 and P["rsi2"].iloc[t - 1] > 90: trig.append("RSI 2 har vänt ner")
    chk("trigger", bool(trig), 5 if len(trig) == 1 else 10,
        ("Vändningstecken: " + ", ".join(trig) + ".") if trig else "Inga vändningstecken än.", mx=10)

    # Nivåer: ogiltig under rekylbotten och 50-dagars, mål = tidigare topp (Raschke: retest av toppen)
    inv = min(ext, s50) - STOP_BUFFER_ATR * a if up else max(ext, s50) + STOP_BUFFER_ATR * a
    if abs(close - inv) > 3 * a:
        inv = ext - STOP_BUFFER_ATR * a if up else ext + STOP_BUFFER_ATR * a
    risk = abs(close - inv)
    t1 = swing
    beyond = sorted({x["price"] for x in levels if (x["price"] - swing) * side > 0.5 * a}, reverse=not up)
    t2 = beyond[0] if beyond else swing + side * 2 * a
    if (t1 - close) * side < 0.5 * a:
        t1, t2 = t2, t2 + side * 2 * a
    rr1, rr2 = abs(t1 - close) / risk if risk else 0, abs(t2 - close) / risk if risk else 0
    better = (t1 + MIN_RR * inv) / (1 + MIN_RR)
    better_entry = float(better) if rr1 < MIN_RR and (better - inv) * side > 0.25 * a else None
    quality = 100 * score / maxp if maxp else 0
    ctx = ("Köp svaghet i styrka: rekyl i en etablerad upptrend. Den typ av setup Raschke, Connors, Minervini och Kullamägi bygger sina system kring."
           if up else "Sälj-styrka-i-svaghet: studs i en etablerad nedtrend.")
    return {"family": "pullback", "side": side, "type": "Rekyl i upptrend" if up else "Studs i nedtrend",
            "stage": "Bekräftelse" if trig else "Bildas", "quality": round(max(0, min(100, quality)), 0),
            "checks": checks, "context": ctx, "with_trend": True,
            "ext_i": i_ext, "ext_price": float(ext), "ext_age": int(t - i_ext), "escape_atr": round(escape, 2),
            "move_pct": round(100 * (ext / swing - 1), 1), "level": lvl, "divergence": [], "div_info": None,
            "patterns": pats, "triggers": trig,
            "plan": {"price": float(close), "invalid": float(inv), "t1": float(t1), "t2": float(t2),
                     "risk_pct": round(100 * risk / close, 2), "t1_pct": round(100 * (t1 / close - 1), 2),
                     "t2_pct": round(100 * (t2 / close - 1), 2), "rr1": round(rr1, 2), "rr2": round(rr2, 2),
                     "better_entry": better_entry, "ema20": None},
            "earn_days": None if not np.isfinite(P["earn_days"].iloc[t]) else int(P["earn_days"].iloc[t]),
            "valid": rr1 >= MIN_RR and quality >= MIN_QUALITY}


def evaluate_all(df, P, t, levels=None):
    """Alla setups (vändning och rekyl, båda håll) på dag t."""
    out = []
    for fn in (evaluate, evaluate_pullback):
        for side in (1, -1):
            s = fn(df, P, t, side, levels)
            if s:
                out.append(s)
    return out


def with_trigger(fn):
    """Lägger till trigger-entry i planen för en evaluate-funktion."""
    def wrapped(df, P, t, side, levels=None):
        s = fn(df, P, t, side, levels)
        if s:
            a = float(P["atr"].iloc[t])
            add_trigger(s["plan"], side, df.high.to_numpy(float), df.low.to_numpy(float), t, a)
        return s
    wrapped.__name__ = fn.__name__
    return wrapped


evaluate = with_trigger(evaluate)
evaluate_pullback = with_trigger(evaluate_pullback)

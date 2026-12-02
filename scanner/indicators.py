"""Indikatorer och röster.

Varje röst returnerar en serie med +1 (talar för long), -1 (talar för short) eller 0 (neutral).
Rösterna är indelade i tre grupper: trend, oscillatorer och volym.
Allt beräknas på hela historiken så att samma kod används både för dagens analys och för backtestet.
"""
import numpy as np
import pandas as pd


# ---------- Grundfunktioner ----------

def sma(s, n):
    return s.rolling(n, min_periods=n).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rma(s, n):  # Wilder-utjämning
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def wma(s, n):
    w = np.arange(1, n + 1, dtype=float)
    return s.rolling(n, min_periods=n).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)


def hma(s, n):
    return wma(2 * wma(s, n // 2) - wma(s, n), int(np.sqrt(n)))


def dema(s, n):
    e = ema(s, n)
    return 2 * e - ema(e, n)


def tema(s, n):
    e1 = ema(s, n)
    e2 = ema(e1, n)
    return 3 * e1 - 3 * e2 + ema(e2, n)


def kama(s, n=10, fast=2, slow=30):
    x = s.to_numpy(dtype=float)
    out = np.full(len(x), np.nan)
    fsc, ssc = 2 / (fast + 1), 2 / (slow + 1)
    for i in range(n, len(x)):
        change = abs(x[i] - x[i - n])
        vol = np.sum(np.abs(np.diff(x[i - n:i + 1])))
        er = change / vol if vol else 0
        sc = (er * (fsc - ssc) + ssc) ** 2
        prev = out[i - 1] if not np.isnan(out[i - 1]) else x[i - 1]
        out[i] = prev + sc * (x[i] - prev)
    return pd.Series(out, index=s.index)


def vwma(c, v, n):
    return (c * v).rolling(n).sum() / v.rolling(n).sum()


def true_range(h, l, c):
    pc = c.shift()
    return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)


def atr(h, l, c, n=14):
    return rma(true_range(h, l, c), n)


def adx(h, l, c, n=14):
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
    tr = rma(true_range(h, l, c), n)
    pdi = 100 * rma(pdm, n) / tr
    mdi = 100 * rma(mdm, n) / tr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return rma(dx, n), pdi, mdi


def rsi(c, n=14):
    d = c.diff()
    g, lo = rma(d.clip(lower=0), n), rma(-d.clip(upper=0), n)
    return 100 - 100 / (1 + g / lo.replace(0, np.nan))


def stoch(h, l, c, k=14, d=3, smooth=3):
    ll, hh = l.rolling(k).min(), h.rolling(k).max()
    kk = sma(100 * (c - ll) / (hh - ll).replace(0, np.nan), smooth)
    return kk, sma(kk, d)


def psar(h, l, step=0.02, mx=0.2):
    hi, lo = h.to_numpy(float), l.to_numpy(float)
    n = len(hi)
    out = np.full(n, np.nan)
    trend = np.zeros(n)
    if n < 3:
        return pd.Series(out, index=h.index), pd.Series(trend, index=h.index)
    up, af, ep, sar = True, step, hi[0], lo[0]
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if up:
            sar = min(sar, lo[i - 1], lo[i - 2] if i > 1 else lo[i - 1])
            if lo[i] < sar:
                up, sar, ep, af = False, ep, lo[i], step
            elif hi[i] > ep:
                ep, af = hi[i], min(af + step, mx)
        else:
            sar = max(sar, hi[i - 1], hi[i - 2] if i > 1 else hi[i - 1])
            if hi[i] > sar:
                up, sar, ep, af = True, ep, hi[i], step
            elif lo[i] < ep:
                ep, af = lo[i], min(af + step, mx)
        out[i], trend[i] = sar, 1 if up else -1
    return pd.Series(out, index=h.index), pd.Series(trend, index=h.index)


def supertrend(h, l, c, n=10, mult=3.0):
    a = atr(h, l, c, n).to_numpy()
    hl2 = ((h + l) / 2).to_numpy()
    cc = c.to_numpy(float)
    ub, lb = hl2 + mult * a, hl2 - mult * a
    fub, flb = ub.copy(), lb.copy()
    dirn = np.zeros(len(cc))
    for i in range(1, len(cc)):
        if np.isnan(a[i]):
            continue
        fub[i] = ub[i] if (np.isnan(fub[i - 1]) or ub[i] < fub[i - 1] or cc[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (np.isnan(flb[i - 1]) or lb[i] > flb[i - 1] or cc[i - 1] < flb[i - 1]) else flb[i - 1]
        prev = dirn[i - 1] if dirn[i - 1] != 0 else 1
        if prev == 1 and cc[i] < flb[i]:
            dirn[i] = -1
        elif prev == -1 and cc[i] > fub[i]:
            dirn[i] = 1
        else:
            dirn[i] = prev
    return pd.Series(dirn, index=c.index)


# ---------- Hjälp för röster ----------

def _sign(cond_long, cond_short, index):
    out = pd.Series(0, index=index, dtype=float)
    out[cond_long.fillna(False)] = 1
    out[cond_short.fillna(False)] = -1
    return out


def _above(a, b):
    return _sign(a > b, a < b, a.index)


def _osc(val, low, high, rising):
    """Klassisk oscillatorregel: översålt och vänder upp = köp, överköpt och vänder ner = sälj."""
    return _sign((val < low) & rising, (val > high) & ~rising, val.index)


# ---------- Alla röster ----------

def compute_votes(df):
    """df: kolumner open, high, low, close, volume. Returnerar (votes, info).
    votes: DataFrame med en kolumn per indikator (+1/0/-1).
    info: dict gruppnamn -> lista med kolumnnamn, samt hjälpserier (ADX, ATR)."""
    o, h, l, c, v = df.open, df.high, df.low, df.close, df.volume.replace(0, np.nan)
    idx = c.index
    V, groups = {}, {"trend": [], "osc": [], "vol": []}

    def add(group, name, series):
        V[name] = series
        groups[group].append(name)

    # --- TREND: glidande medelvärden (21 st) ---
    for n in (5, 10, 20, 30, 50, 100, 200):
        add("trend", f"Pris vs SMA {n}", _above(c, sma(c, n)))
        add("trend", f"Pris vs EMA {n}", _above(c, ema(c, n)))
    add("trend", "Pris vs WMA 20", _above(c, wma(c, 20)))
    add("trend", "Pris vs HMA 9", _above(c, hma(c, 9)))
    add("trend", "Pris vs HMA 21", _above(c, hma(c, 21)))
    add("trend", "Pris vs VWMA 20", _above(c, vwma(c, v, 20)))
    add("trend", "Pris vs DEMA 20", _above(c, dema(c, 20)))
    add("trend", "Pris vs TEMA 20", _above(c, tema(c, 20)))
    add("trend", "Pris vs KAMA 10", _above(c, kama(c, 10)))

    # --- TREND: korsningar och lutningar ---
    add("trend", "SMA 20/50-kors", _above(sma(c, 20), sma(c, 50)))
    add("trend", "SMA 50/200 (golden/death cross)", _above(sma(c, 50), sma(c, 200)))
    add("trend", "EMA 9/21-kors", _above(ema(c, 9), ema(c, 21)))
    add("trend", "EMA 12/26-kors", _above(ema(c, 12), ema(c, 26)))
    add("trend", "SMA 50 lutning", _sign(sma(c, 50).diff(5) > 0, sma(c, 50).diff(5) < 0, idx))
    add("trend", "SMA 200 lutning", _sign(sma(c, 200).diff(10) > 0, sma(c, 200).diff(10) < 0, idx))

    macd = ema(c, 12) - ema(c, 26)
    sig = ema(macd, 9)
    add("trend", "MACD vs signallinje", _above(macd, sig))
    add("trend", "MACD över/under noll", _sign(macd > 0, macd < 0, idx))
    hist = macd - sig
    add("trend", "MACD-histogram stiger", _sign(hist.diff() > 0, hist.diff() < 0, idx))

    ax, pdi, mdi = adx(h, l, c)
    add("trend", "ADX/DMI (+DI vs -DI, ADX>20)", _sign((pdi > mdi) & (ax > 20), (mdi > pdi) & (ax > 20), idx))
    aup = 100 * h.rolling(26).apply(lambda x: x.argmax(), raw=True) / 25
    adn = 100 * l.rolling(26).apply(lambda x: x.argmin(), raw=True) / 25
    add("trend", "Aroon 25", _sign((aup > 70) & (aup > adn), (adn > 70) & (adn > aup), idx))
    sar, sar_tr = psar(h, l)
    add("trend", "Parabolic SAR", _sign(sar_tr > 0, sar_tr < 0, idx))
    add("trend", "Supertrend 10/3", _sign(supertrend(h, l, c) > 0, supertrend(h, l, c) < 0, idx))

    tenkan = (h.rolling(9).max() + l.rolling(9).min()) / 2
    kijun = (h.rolling(26).max() + l.rolling(26).min()) / 2
    span_a = ((tenkan + kijun) / 2).shift(26)
    span_b = ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    ctop, cbot = pd.concat([span_a, span_b], axis=1).max(axis=1), pd.concat([span_a, span_b], axis=1).min(axis=1)
    add("trend", "Ichimoku: pris vs moln", _sign(c > ctop, c < cbot, idx))
    add("trend", "Ichimoku: Tenkan vs Kijun", _above(tenkan, kijun))
    add("trend", "Ichimoku: pris vs Kijun", _above(c, kijun))
    don_mid = (h.rolling(20).max() + l.rolling(20).min()) / 2
    add("trend", "Donchian 20 mittlinje", _above(c, don_mid))
    slope = c.rolling(20).apply(lambda x: np.polyfit(np.arange(len(x)), x, 1)[0], raw=True)
    add("trend", "Linjär regression 20 lutning", _sign(slope > 0, slope < 0, idx))
    tr14 = true_range(h, l, c).rolling(14).sum()
    vip = (h - l.shift()).abs().rolling(14).sum() / tr14
    vim = (l - h.shift()).abs().rolling(14).sum() / tr14
    add("trend", "Vortex 14", _above(vip, vim))
    trix = ema(ema(ema(c, 15), 15), 15).pct_change() * 100
    add("trend", "TRIX 15", _above(trix, ema(trix, 9)))
    rcma = lambda r, s_: sma(c.pct_change(r) * 100, s_)
    kst = rcma(10, 10) + 2 * rcma(15, 10) + 3 * rcma(20, 10) + 4 * rcma(30, 15)
    add("trend", "KST", _above(kst, sma(kst, 9)))
    ppo = 100 * (ema(c, 12) - ema(c, 26)) / ema(c, 26)
    add("trend", "PPO vs signal", _above(ppo, ema(ppo, 9)))
    add("trend", "Higher highs/lows (20d)", _sign((h.rolling(10).max() > h.shift(10).rolling(10).max()) & (l.rolling(10).min() > l.shift(10).rolling(10).min()),
                                                  (h.rolling(10).max() < h.shift(10).rolling(10).max()) & (l.rolling(10).min() < l.shift(10).rolling(10).min()), idx))

    # --- OSCILLATORER ---
    for n in (7, 14, 21):
        r = rsi(c, n)
        add("osc", f"RSI {n}", _osc(r, 30, 70, r.diff() > 0))
    r14 = rsi(c, 14)
    add("osc", "RSI 14 över/under 50", _sign(r14 > 55, r14 < 45, idx))
    k, d = stoch(h, l, c)
    add("osc", "Stochastic 14/3/3", _sign((k < 20) & (k > d), (k > 80) & (k < d), idx))
    k2, d2 = stoch(h, l, c, 5, 3, 3)
    add("osc", "Stochastic 5/3/3 (snabb)", _sign((k2 < 20) & (k2 > d2), (k2 > 80) & (k2 < d2), idx))
    rr = rsi(c, 14)
    srsi = 100 * (rr - rr.rolling(14).min()) / (rr.rolling(14).max() - rr.rolling(14).min()).replace(0, np.nan)
    sk = sma(srsi, 3)
    sd = sma(sk, 3)
    add("osc", "Stochastic RSI", _sign((sk < 20) & (sk > sd), (sk > 80) & (sk < sd), idx))
    tp = (h + l + c) / 3
    cci = (tp - sma(tp, 20)) / (0.015 * tp.rolling(20).apply(lambda x: np.mean(np.abs(x - x.mean())), raw=True))
    add("osc", "CCI 20", _osc(cci, -100, 100, cci.diff() > 0))
    wr = -100 * (h.rolling(14).max() - c) / (h.rolling(14).max() - l.rolling(14).min()).replace(0, np.nan)
    add("osc", "Williams %R 14", _osc(wr, -80, -20, wr.diff() > 0))
    mom = c - c.shift(10)
    add("osc", "Momentum 10", _sign((mom > 0) & (mom.diff() > 0), (mom < 0) & (mom.diff() < 0), idx))
    for n in (9, 21):
        roc = c.pct_change(n) * 100
        add("osc", f"ROC {n}", _sign(roc > 0, roc < 0, idx))
    ao = sma((h + l) / 2, 5) - sma((h + l) / 2, 34)
    add("osc", "Awesome Oscillator", _sign((ao > 0) & (ao.diff() > 0), (ao < 0) & (ao.diff() < 0), idx))
    bp = c - pd.concat([l, c.shift()], axis=1).min(axis=1)
    trr = pd.concat([h, c.shift()], axis=1).max(axis=1) - pd.concat([l, c.shift()], axis=1).min(axis=1)
    uo = 100 * (4 * bp.rolling(7).sum() / trr.rolling(7).sum() + 2 * bp.rolling(14).sum() / trr.rolling(14).sum()
                + bp.rolling(28).sum() / trr.rolling(28).sum()) / 7
    add("osc", "Ultimate Oscillator", _osc(uo, 30, 70, uo.diff() > 0))
    e13 = ema(c, 13)
    bull, bear = h - e13, l - e13
    add("osc", "Elder Bull/Bear Power", _sign((e13.diff() > 0) & (bear < 0) & (bear.diff() > 0), (e13.diff() < 0) & (bull > 0) & (bull.diff() < 0), idx))
    dd = c.diff()
    cmo = 100 * (dd.clip(lower=0).rolling(14).sum() - (-dd.clip(upper=0)).rolling(14).sum()) / dd.abs().rolling(14).sum()
    add("osc", "Chande Momentum 14", _osc(cmo, -50, 50, cmo.diff() > 0))
    tsi = 100 * ema(ema(dd, 25), 13) / ema(ema(dd.abs(), 25), 13)
    add("osc", "TSI 25/13", _above(tsi, ema(tsi, 7)))
    hh, ll = h.rolling(10).max(), l.rolling(10).min()
    val = (2 * ((h + l) / 2 - ll) / (hh - ll).replace(0, np.nan) - 1).clip(-0.999, 0.999)
    val = val.ewm(alpha=0.33, adjust=False).mean().clip(-0.999, 0.999)
    fish = 0.5 * np.log((1 + val) / (1 - val))
    add("osc", "Fisher Transform 10", _sign((fish < -1.5) & (fish.diff() > 0), (fish > 1.5) & (fish.diff() < 0), idx))
    cop = wma(c.pct_change(14) * 100 + c.pct_change(11) * 100, 10)
    add("osc", "Coppock-kurva", _sign((cop < 0) & (cop.diff() > 0), (cop > 0) & (cop.diff() < 0), idx))
    mid, sd20 = sma(c, 20), c.rolling(20).std()
    pb = (c - (mid - 2 * sd20)) / (4 * sd20).replace(0, np.nan)
    add("osc", "Bollinger %B", _sign(pb < 0.05, pb > 0.95, idx))
    kc_mid, a20 = ema(c, 20), atr(h, l, c, 20)
    add("osc", "Keltner-kanal", _sign(c < kc_mid - 2 * a20, c > kc_mid + 2 * a20, idx))
    dpo = c - sma(c, 20).shift(11)
    add("osc", "DPO 20", _sign(dpo > 0, dpo < 0, idx))
    zs = (c - sma(c, 20)) / sd20.replace(0, np.nan)
    add("osc", "Z-score 20 (avvikelse)", _sign(zs < -2, zs > 2, idx))
    rsi2 = rsi(c, 2)
    add("osc", "Connors RSI 2", _sign((rsi2 < 10) & (c > sma(c, 200)), (rsi2 > 90) & (c < sma(c, 200)), idx))
    smi_d = c - (h.rolling(10).max() + l.rolling(10).min()) / 2
    smi_r = h.rolling(10).max() - l.rolling(10).min()
    smi = 100 * ema(ema(smi_d, 3), 3) / (0.5 * ema(ema(smi_r, 3), 3)).replace(0, np.nan)
    add("osc", "Stochastic Momentum Index", _sign((smi < -40) & (smi > ema(smi, 3)), (smi > 40) & (smi < ema(smi, 3)), idx))
    rvi_n = ((c - o) + 2 * (c.shift() - o.shift()) + 2 * (c.shift(2) - o.shift(2)) + (c.shift(3) - o.shift(3))) / 6
    rvi_d = ((h - l) + 2 * (h.shift() - l.shift()) + 2 * (h.shift(2) - l.shift(2)) + (h.shift(3) - l.shift(3))) / 6
    rvi = rvi_n.rolling(10).sum() / rvi_d.rolling(10).sum()
    rvs = (rvi + 2 * rvi.shift() + 2 * rvi.shift(2) + rvi.shift(3)) / 6
    add("osc", "Relative Vigor Index", _above(rvi, rvs))
    bop = ((c - o) / (h - l).replace(0, np.nan)).rolling(14).mean()
    add("osc", "Balance of Power 14", _sign(bop > 0.1, bop < -0.1, idx))

    # --- VOLYM ---
    obv = (np.sign(c.diff()).fillna(0) * v.fillna(0)).cumsum()
    add("vol", "OBV vs SMA 20", _above(obv, sma(obv, 20)))
    add("vol", "OBV lutning 10d", _sign(obv.diff(10) > 0, obv.diff(10) < 0, idx))
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan)
    cmf = (mfm * v).rolling(20).sum() / v.rolling(20).sum()
    add("vol", "Chaikin Money Flow 20", _sign(cmf > 0.05, cmf < -0.05, idx))
    ad = (mfm.fillna(0) * v.fillna(0)).cumsum()
    add("vol", "A/D-linje vs SMA 20", _above(ad, sma(ad, 20)))
    cho = ema(ad, 3) - ema(ad, 10)
    add("vol", "Chaikin Oscillator", _sign(cho > 0, cho < 0, idx))
    rmf = tp * v
    pos = rmf.where(tp > tp.shift(), 0).rolling(14).sum()
    neg = rmf.where(tp < tp.shift(), 0).rolling(14).sum()
    mfi = 100 - 100 / (1 + pos / neg.replace(0, np.nan))
    add("vol", "Money Flow Index 14", _osc(mfi, 20, 80, mfi.diff() > 0))
    fi = ema(c.diff() * v, 13)
    add("vol", "Force Index 13", _sign(fi > 0, fi < 0, idx))
    eom = sma(((h + l) / 2 - (h.shift() + l.shift()) / 2) / ((v / 1e6) / (h - l).replace(0, np.nan)), 14)
    add("vol", "Ease of Movement 14", _sign(eom > 0, eom < 0, idx))
    pvt = (c.pct_change() * v).cumsum()
    add("vol", "Price Volume Trend", _above(pvt, sma(pvt, 20)))
    vwap20 = (tp * v).rolling(20).sum() / v.rolling(20).sum()
    add("vol", "Rullande VWAP 20", _above(c, vwap20))
    relv = v / sma(v, 20)
    add("vol", "Volymbekräftad dag (>1,5x snitt)", _sign((relv > 1.5) & (c > o), (relv > 1.5) & (c < o), idx))
    upv = v.where(c > c.shift(), 0).rolling(20).sum()
    dnv = v.where(c < c.shift(), 0).rolling(20).sum()
    add("vol", "Upp-/nedvolym 20d", _sign(upv > 1.2 * dnv, dnv > 1.2 * upv, idx))
    nvi_chg = c.pct_change().where(v < v.shift(), 0).fillna(0)
    nvi = 1000 * (1 + nvi_chg).cumprod()
    add("vol", "Negative Volume Index", _above(nvi, ema(nvi, 255)))
    kvo = ema(v * np.sign(tp.diff()), 34) - ema(v * np.sign(tp.diff()), 55)
    add("vol", "Klinger Oscillator", _above(kvo, ema(kvo, 13)))

    votes = pd.DataFrame(V, index=idx)
    # Volymröster saknar mening om volymdata saknas (t.ex. index) -> sätt neutral
    if df.volume.fillna(0).sum() == 0:
        votes[groups["vol"]] = 0
    info = {"groups": groups, "adx": ax, "atr": atr(h, l, c, 14),
            "sma50": sma(c, 50), "sma200": sma(c, 200), "ema20": ema(c, 20), "rsi14": r14}
    return votes, info


def regime_weights(adx_value):
    """Trendande marknad -> trendindikatorer väger tyngst. Sidledes -> oscillatorer."""
    if np.isnan(adx_value):
        return 0.5, 0.5, "okänd"
    if adx_value >= 25:
        return 0.7, 0.3, "trendande"
    if adx_value <= 20:
        return 0.3, 0.7, "sidledes"
    return 0.5, 0.5, "övergång"


def group_scores(votes, groups):
    """Poäng per grupp (-100..100) per dag."""
    out = {}
    for g, cols in groups.items():
        out[g] = votes[cols].mean(axis=1) * 100
    return pd.DataFrame(out)


def composite_series(votes, info):
    gs = group_scores(votes, info["groups"])
    a = info["adx"]
    wt = np.where(a >= 25, 0.7, np.where(a <= 20, 0.3, 0.5))
    wo = 1 - wt
    comp = 0.8 * (wt * gs["trend"] + wo * gs["osc"]) + 0.2 * gs["vol"]
    return comp, gs

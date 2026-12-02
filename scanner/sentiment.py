"""Vad allmänheten tycker: inlägg från sociala medier de senaste 48 timmarna.

Källor:
- StockTwits: öppet, ingen nyckel. Amerikanska aktier och krypto. Användarna märker själva inlägg som Bullish/Bearish.
- Bluesky: öppen sökning. Om den blockeras används ett gratis app-lösenord (BSKY_HANDLE, BSKY_APP_PASSWORD).
- Reddit: bara om du har API-nycklar (REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET).
Inlägg utan egen märkning klassas automatiskt med VADER plus en ordlista för finansslang och svenska.
Allt som misslyckas hoppas tyst över; skanningen ska aldrig stoppas av en social källa.
"""
import os
import re
import time
import zlib
import datetime as dt

import numpy as np

UA = "vandningsskanner/1.0 (personal research)"
WINDOW_H = 48
MAX_SAMPLES = 6

# Finansslang som VADER inte förstår (engelska), värden -4..4
FIN_LEX = {
    "bull": 2.0, "bullish": 2.5, "bear": -2.0, "bearish": -2.5, "moon": 2.5, "mooning": 2.5, "rocket": 2.0,
    "calls": 1.5, "call": 1.0, "puts": -1.5, "put": -1.0, "long": 1.0, "short": -1.0, "shorting": -1.5,
    "buy": 1.5, "buying": 1.5, "bought": 1.2, "sell": -1.5, "selling": -1.5, "sold": -1.0, "dump": -2.5,
    "dumping": -2.5, "pump": 1.0, "rip": 1.5, "ripping": 2.0, "squeeze": 1.5, "breakout": 2.0, "breakdown": -2.0,
    "undervalued": 2.0, "overvalued": -2.0, "bagholder": -2.0, "bagholders": -2.0, "rekt": -2.5, "crash": -3.0,
    "crashing": -3.0, "tank": -2.0, "tanking": -2.5, "dip": -0.5, "btfd": 2.0, "hodl": 1.5, "ath": 1.5,
    "support": 0.8, "resistance": -0.5, "oversold": 1.2, "overbought": -1.2, "beat": 1.5, "miss": -1.5,
    "upgrade": 2.0, "downgrade": -2.0, "rally": 2.0, "selloff": -2.5, "capitulation": -1.0, "scam": -3.0,
    "fraud": -3.0, "dilution": -2.0, "bankrupt": -3.5, "green": 1.0, "red": -1.0, "ugly": -2.0,
}
# Svenska ord (VADER kan inte svenska)
SV_LEX = {
    "köp": 1.5, "köper": 1.5, "köpt": 1.2, "köpläge": 2.0, "sälj": -1.5, "säljer": -1.5, "sålt": -1.0,
    "blanka": -1.5, "blankar": -1.5, "raket": 2.5, "stiger": 1.5, "rusar": 2.0, "faller": -1.5, "rasar": -2.5,
    "ras": -2.5, "dumpa": -2.0, "dumpar": -2.0, "kört": -1.0, "billig": 1.5, "billigt": 1.5, "dyr": -1.5,
    "dyrt": -1.5, "undervärderad": 2.0, "övervärderad": -2.0, "stark": 1.5, "starkt": 1.5, "svag": -1.5,
    "svagt": -1.5, "uppåt": 1.5, "nedåt": -1.5, "botten": 0.8, "toppen": -0.5, "lyft": 1.5, "kursmål": 0.5,
    "uppgradering": 2.0, "nedgradering": -2.0, "vinstvarning": -3.0, "emission": -1.5, "nyemission": -2.0,
    "konkurs": -3.5, "bra": 1.5, "dålig": -1.5, "dåligt": -1.5, "grymt": 2.0, "katastrof": -3.0, "positiv": 1.5,
    "negativ": -1.5, "tjänar": 1.0, "förlust": -1.5, "vinst": 1.2,
}
EMOJI = {"🚀": 2.5, "🌙": 2.0, "📈": 2.0, "💎": 1.5, "🐂": 2.0, "📉": -2.0, "🐻": -2.0, "💩": -2.0, "🔥": 1.0, "😭": -1.5}

_vader = None


def _analyzer():
    global _vader
    if _vader is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _vader = SentimentIntensityAnalyzer()
        _vader.lexicon.update(FIN_LEX)
        _vader.lexicon.update(SV_LEX)
    return _vader


def classify(text):
    """'bull', 'bear' eller 'neutral'."""
    try:
        sc = _analyzer().polarity_scores(text)["compound"]
    except Exception:
        sc = 0.0
    sc += sum(v for k, v in EMOJI.items() if k in text) * 0.1
    return "bull" if sc >= 0.2 else "bear" if sc <= -0.2 else "neutral"


def _get(url, params=None, headers=None, timeout=15):
    import requests
    h = {"User-Agent": UA, **(headers or {})}
    return requests.get(url, params=params, headers=h, timeout=timeout)


def _clean(text, n=220):
    t = re.sub(r"\s+", " ", text or "").strip()
    return t if len(t) <= n else t[:n - 1].rstrip() + "…"


# ---------- Källor ----------

class Sources:
    def __init__(self):
        self.st_ok = True
        self.bsky_token = None
        self.bsky_mode = "open"  # open -> auth -> off
        self.reddit_token = None
        self.errors = {}
        cid, sec = os.environ.get("REDDIT_CLIENT_ID"), os.environ.get("REDDIT_CLIENT_SECRET")
        if cid and sec:
            try:
                import requests
                r = requests.post("https://www.reddit.com/api/v1/access_token", auth=(cid, sec),
                                  data={"grant_type": "client_credentials"}, headers={"User-Agent": UA}, timeout=15)
                self.reddit_token = r.json().get("access_token")
            except Exception as e:
                self.errors["Reddit"] = str(e)

    def stocktwits(self, symbol, since, pages=4):
        if not self.st_ok or not symbol:
            return []
        out, max_id = [], None
        for _ in range(pages):
            try:
                r = _get(f"https://api.stocktwits.com/api/2/streams/symbol/{symbol}.json",
                         params={"max": max_id} if max_id else None)
                if r.status_code == 429:
                    self.st_ok = False
                    self.errors["StockTwits"] = "rate limit"
                    break
                if r.status_code != 200:
                    break
                msgs = r.json().get("messages", [])
            except Exception as e:
                self.errors["StockTwits"] = str(e)
                self.st_ok = False  # nätverksfel: försök inte igen för varje instrument
                break
            if not msgs:
                break
            for m in msgs:
                t = dt.datetime.fromisoformat(m["created_at"].replace("Z", "+00:00"))
                if t < since:
                    return out
                lab = ((m.get("entities") or {}).get("sentiment") or {}).get("basic")
                text = m.get("body", "")
                out.append({"src": "StockTwits", "time": t, "text": text,
                            "label": "bull" if lab == "Bullish" else "bear" if lab == "Bearish" else classify(text),
                            "own_label": lab is not None, "likes": ((m.get("likes") or {}).get("total") or 0),
                            "url": f"https://stocktwits.com/{(m.get('user') or {}).get('username', '')}/message/{m.get('id')}"})
            max_id = msgs[-1]["id"] - 1
            time.sleep(0.6)
        return out

    def bluesky(self, query, since):
        if self.bsky_mode == "off" or not query:
            return []
        params = {"q": query, "sort": "latest", "limit": 100, "since": since.strftime("%Y-%m-%dT%H:%M:%SZ")}
        for _ in range(2):
            try:
                if self.bsky_mode == "open":
                    r = _get("https://api.bsky.app/xrpc/app.bsky.feed.searchPosts", params=params)
                else:
                    r = _get("https://bsky.social/xrpc/app.bsky.feed.searchPosts", params=params,
                             headers={"Authorization": f"Bearer {self.bsky_token}"})
                if r.status_code in (401, 403) and self.bsky_mode == "open":
                    if not self._bsky_login():
                        self.bsky_mode = "off"
                        self.errors["Bluesky"] = "sökningen kräver inloggning (lägg in BSKY_HANDLE och BSKY_APP_PASSWORD)"
                        return []
                    continue
                if r.status_code != 200:
                    return []
                posts = r.json().get("posts", [])
                break
            except Exception as e:
                self.errors["Bluesky"] = str(e)
                self.bsky_mode = "off"
                return []
        else:
            return []
        out = []
        for p in posts:
            rec = p.get("record") or {}
            try:
                t = dt.datetime.fromisoformat(rec.get("createdAt", "").replace("Z", "+00:00"))
            except ValueError:
                continue
            if t < since:
                continue
            text = rec.get("text", "")
            handle = (p.get("author") or {}).get("handle", "")
            rkey = p.get("uri", "").split("/")[-1]
            out.append({"src": "Bluesky", "time": t, "text": text, "label": classify(text), "own_label": False,
                        "likes": p.get("likeCount") or 0, "url": f"https://bsky.app/profile/{handle}/post/{rkey}"})
        time.sleep(0.4)
        return out

    def _bsky_login(self):
        h, pw = os.environ.get("BSKY_HANDLE"), os.environ.get("BSKY_APP_PASSWORD")
        if not (h and pw):
            return False
        try:
            import requests
            r = requests.post("https://bsky.social/xrpc/com.atproto.server.createSession",
                              json={"identifier": h, "password": pw}, timeout=15)
            self.bsky_token = r.json().get("accessJwt")
            self.bsky_mode = "auth" if self.bsky_token else "off"
            return bool(self.bsky_token)
        except Exception:
            return False

    def reddit(self, query, since, subs):
        if not self.reddit_token or not query:
            return []
        out = []
        try:
            r = _get(f"https://oauth.reddit.com/r/{'+'.join(subs)}/search",
                     params={"q": query, "restrict_sr": 1, "sort": "new", "t": "week", "limit": 50},
                     headers={"Authorization": f"bearer {self.reddit_token}"})
            posts = [c["data"] for c in r.json().get("data", {}).get("children", [])]
        except Exception as e:
            self.errors["Reddit"] = str(e)
            return []
        posts = [p for p in posts if dt.datetime.fromtimestamp(p["created_utc"], dt.timezone.utc) >= since]
        for p in posts:
            text = (p.get("title", "") + ". " + (p.get("selftext") or ""))
            out.append({"src": "Reddit", "time": dt.datetime.fromtimestamp(p["created_utc"], dt.timezone.utc),
                        "text": text, "label": classify(text), "own_label": False, "likes": p.get("score", 0),
                        "url": "https://www.reddit.com" + p.get("permalink", "")})
        # Kommentarer från de mest aktiva trådarna
        for p in sorted(posts, key=lambda x: -x.get("num_comments", 0))[:3]:
            try:
                r = _get(f"https://oauth.reddit.com/comments/{p['id']}", params={"limit": 50, "depth": 1},
                         headers={"Authorization": f"bearer {self.reddit_token}"})
                for c in r.json()[1]["data"]["children"]:
                    d = c.get("data", {})
                    if "body" not in d:
                        continue
                    t = dt.datetime.fromtimestamp(d["created_utc"], dt.timezone.utc)
                    if t >= since:
                        out.append({"src": "Reddit", "time": t, "text": d["body"], "label": classify(d["body"]),
                                    "own_label": False, "likes": d.get("score", 0),
                                    "url": "https://www.reddit.com" + d.get("permalink", "")})
            except Exception:
                continue
        time.sleep(0.7)
        return out


US_SUBS = ["stocks", "wallstreetbets", "investing", "StockMarket", "options", "ValueInvesting"]
SE_SUBS = ["aktiemarknaden", "ISKbets", "PrivatEkonomi", "sweden"]
CRYPTO_SUBS = ["CryptoCurrency", "Bitcoin", "ethereum", "CryptoMarkets"]


def _base_name(name):
    return re.sub(r"\s+(A|B|C|SDB)$", "", name).strip()


def queries(ticker, name, market):
    """Vad som söks på i varje källa."""
    base = _base_name(name)
    if market == "Krypto":
        sym = ticker.split("-")[0]
        return {"st": f"{sym}.X", "bsky": f"${sym}", "reddit": f"{sym} OR {base}", "subs": CRYPTO_SUBS}
    if market == "USA":
        return {"st": ticker.replace("-", "."), "bsky": f"${ticker.replace('-', '.')}", "reddit": f"{ticker} OR \"{base}\"", "subs": US_SUBS}
    return {"st": None, "bsky": f"\"{base}\" aktie", "reddit": f"\"{base}\"", "subs": SE_SUBS}


def collect(src, ticker, name, market, now=None):
    now = now or dt.datetime.now(dt.timezone.utc)
    since = now - dt.timedelta(hours=WINDOW_H)
    q = queries(ticker, name, market)
    items = src.stocktwits(q["st"], since) + src.bluesky(q["bsky"], since) + src.reddit(q["reddit"], since, q["subs"])
    # ta bort dubbletter
    seen, uniq = set(), []
    for it in items:
        k = (it["src"], it["text"][:80])
        if k not in seen:
            seen.add(k)
            uniq.append(it)
    return summarize(uniq, now)


def summarize(items, now):
    def count(lst):
        n = len(lst)
        b = sum(1 for x in lst if x["label"] == "bull")
        s = sum(1 for x in lst if x["label"] == "bear")
        return {"n": n, "bull": b, "bear": s, "neutral": n - b - s,
                "bull_pct": round(100 * b / n) if n else None, "bear_pct": round(100 * s / n) if n else None}
    d24 = [x for x in items if x["time"] >= now - dt.timedelta(hours=24)]
    prev = [x for x in items if x["time"] < now - dt.timedelta(hours=24)]
    by_src = {}
    for x in items:
        by_src.setdefault(x["src"], []).append(x)
    # Exempel: de mest gillade positiva och negativa, plus det senaste
    pick = []
    for lab in ("bull", "bear"):
        pick += sorted([x for x in items if x["label"] == lab], key=lambda x: (-x["likes"], -x["time"].timestamp()))[:MAX_SAMPLES // 2]
    pick = sorted(pick, key=lambda x: -x["time"].timestamp())
    return {
        "h24": count(d24), "h48": count(items), "prev24": len(prev),
        "change_pct": round(100 * (len(d24) / len(prev) - 1)) if prev else None,
        "own_label_share": round(100 * sum(1 for x in items if x["own_label"]) / len(items)) if items else None,
        "by_source": {k: count(v) for k, v in by_src.items()},
        "samples": [{"src": x["src"], "time": x["time"].strftime("%Y-%m-%d %H:%M"), "text": _clean(x["text"]),
                     "label": x["label"], "url": x["url"], "own": x["own_label"]} for x in pick],
    }


def demo(ticker, market):
    rng = np.random.default_rng(zlib.crc32(("s" + ticker).encode()))
    n48 = int(rng.integers(0, 120 if market != "Sverige" else 25))
    n24 = int(n48 * rng.uniform(0.3, 0.8))
    bp = rng.uniform(0.2, 0.75)
    def mk(n):
        b = int(n * bp); s = int(n * rng.uniform(0.1, 1 - bp))
        return {"n": n, "bull": b, "bear": s, "neutral": n - b - s, "bull_pct": round(100 * b / n) if n else None,
                "bear_pct": round(100 * s / n) if n else None}
    src = ["StockTwits", "Bluesky"] if market != "Sverige" else ["Bluesky"]
    return {"h24": mk(n24), "h48": mk(n48), "prev24": n48 - n24,
            "change_pct": round(100 * (n24 / (n48 - n24) - 1)) if n48 - n24 > 0 else None,
            "own_label_share": 60 if market != "Sverige" else 0,
            "by_source": {s_: mk(n48 // len(src)) for s_ in src},
            "samples": [{"src": src[0], "time": "2026-12-01 21:14", "text": "Påhittat exempelinlägg (demo).",
                         "label": "bull", "url": "#", "own": True}] if n48 else [], "demo": True}

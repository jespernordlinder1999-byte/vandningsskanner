# Vändningsskanner

Letar efter bottnar och toppar som håller på att bildas **just nu** i Bitcoin, Ethereum och de större svenska och amerikanska aktierna på Avanza. Den körs varje natt på dagsdata.

Skannern föreslår inga trades. Den visar setups och nivåer att bevaka, och beslutet tar du själv.

## Vad som räknas som en setup

Grundkrav, alla måste vara uppfyllda:
- **Färsk swing-punkt:** dagens 20-dagarsbotten (eller -topp) sattes inom de senaste 5 dagarna.
- **Utsträckt rörelse in:** minst 3 ATR från toppen (eller botten) de senaste 30 dagarna.
- **Inte för sent:** priset har inte gått mer än 1,5 ATR från botten eller toppen.

Därefter vägs bevisen ihop till en kvalitetspoäng mellan 0 och 100:

| Kontroll | Max |
|---|---|
| Utsträckt rörelse (fler ATR ger fler poäng) | 10 |
| Träffar en känd nivå där priset vänt tidigare, eller 200-dagars | 20 |
| Oscillatorer i extremläge (12 st, till exempel RSI, Stochastic, CCI, MFI, Bollinger) | 15 |
| Divergens i RSI, MACD-histogram, OBV eller MFI mot föregående botten/topp | 20 |
| Candlemönster för vändning (hammer, engulfing, morning star med flera) | 15 |
| Volymtopp vid botten (kapitulation) eller toppen (klimax) | 5 |
| Vändningstecken (stängt över bottendagens högsta, Stochastic-kors, RSI tillbaka över 30 m.m.) | 10 |
| Med den långa trenden (rekyl i upptrend) / mot den | +5 / −5 |

Nya kontroller från dokumenterat framgångsrika traders:
- **Falskt utbrott (Raschke & Connors "Turtle Soup", Wyckoff "spring"):** priset bröt under en tidigare 20-dagarsbotten som var minst 4 dagar gammal, eller under ett stöd, men stängde tillbaka över. (15 p)
- **Volymen torkar ut efteråt (Wyckoff, Minervini):** efter botten är volymen under snittet och lägre än vid botten. (6 p)
- **Relativ styrka (Minervini, O'Neil, Kullamägi):** aktien höll emot index senaste 20 dagarna, eller har RS-rank ≥ 70. (8 p)

Kvaliteten räknas som andel av möjliga poäng (0–100).

### Setup-familj 2: Rekyl i stark trend
Bygger på Raschkes "Holy Grail" (ADX > 30, rekyl till 20 EMA), Connors RSI 2 (över 200-dagars, RSI 2 < 10) och Kullamägis 10/20/50-dagars. Krav: över 200-dagars, 50 över 200, ADX ≥ 25, ny 60-dagarstopp inom 30 dagar, rekyl ner till EMA 20. Kontroller: trendstyrka, RS-rank, stöd vid medelvärde, RSI 2, volymtorka, gammal nivå, candle, vändningstecken. Mål 1 = toppen före rekylen.

### Datadriven viktning
Efter backtestet tränas en modell (ridge-regression) på vilka kontroller som faktiskt gav bättre utfall. Den ger varje ny setup ett *historiskt förväntat R*, och setups sorteras efter det. Modellen testas på de sista 30 % av historiken som den inte tränats på, och resultatet visas under *Fungerar det?*.

### Fler kontroller (alla backtestas)
- **Marknaden:** indexet (OMXS30, S&P 500 via SPY, eller BTC för ETH) över sitt 50-dagars, eller bottnar/toppar samtidigt. (10 p)
- **Veckografen:** för vändningar, en nivå i veckografen eller vecko-RSI ≤ 40 (≥ 60 för toppar). För rekyler, veckotrend enligt Weinstein: kursen över 10-veckors som ligger över 30-veckors. (8 p)
- **Branschen:** snittet av RS-rank för bolagen i samma bransch, minst 55 för bottnar och högst 45 för toppar. (6 p)

### Filter som slås på automatiskt bara om de hjälper
Varje natt testas om följande gav högre snitt-R på den senaste tredjedelen av historiken: marknadsfilter, rapportfilter (ingen setup med rapport inom 5 handelsdagar), veckofilter, branschfilter och entry på trigger (köp först över setup-dagens högsta inom 3 dagar). Ett filter slås på om det höjde snitt-R med minst 0,05 och lämnade minst 30 setups. Annars visas det bara som information. Rapportdatum visas alltid som varning.

### Universum
Cirka 190 instrument: Bitcoin, Ethereum, ett 80-tal större svenska bolag och drygt 100 stora amerikanska. Setups sorteras efter historiskt förväntat R när modellen har hållit på osedd data (walk-forward, de tre senaste åren), annars efter kvalitet. De tio bästa visas överst.

**Stadier:**
- **Bildas:** setupen finns men priset har inte börjat vända.
- **Bekräftas:** minst ett vändningstecken finns.

**Nivåer:**
- **Ogiltig:** en halv ATR bortom botten eller toppen. Går priset dit var vändningen fel.
- **Mål 1 och mål 2:** nästa nivåer där priset vänt tidigare, eller 50-dagars.
- **EMA 20:** visas som delmål.

**Listor på sidan:**
- **Setups:** kvalitet minst 40 och vinst/risk mot mål 1 minst 2.
- **Bra setup men priset har dragit iväg:** visar vid vilken rekylnivå vinst/risk blir 2.
- **Närmar sig en nivå:** priset är inom 1 ATR från en nivå som vänt minst 3 gånger.

## Vad allmänheten tycker (senaste 24 och 48 timmarna)

För setups, instrument nära en nivå, samt Bitcoin och Ethereum samlas inlägg från sociala medier:

| Källa | Täcker | Kräver |
|---|---|---|
| StockTwits | USA och krypto. Skribenten märker själv inlägget positivt eller negativt | Inget |
| Bluesky | Allt. Svenska bolag söks som "Bolagsnamn aktie" | Inget, eller ett gratis app-lösenord om sökningen blockeras |
| Reddit | r/stocks, r/wallstreetbets, r/aktiemarknaden m.fl. | Egna API-nycklar. Reddit tar enligt uppgift inte emot nya ansökningar |

X/Twitter (betalt API) och svenska forum som Placera, Flashback och Avanza (deras villkor förbjuder skrapning) ingår inte.

Inlägg utan egen märkning klassas automatiskt med VADER och en ordlista för finansslang, emojis och svenska. Ironi och slang kan bli fel. Statistiken visar antal inlägg, andel positiva och negativa, förändringen mot dygnet innan och exempelinlägg med länkar. Den påverkar inte poängen än, eftersom det inte finns historik att backtesta mot. Historiken sparas varje natt i `docs/sentiment_history.csv`, så den kan testas senare.

**Nycklar (valfritt):** GitHub → repot → Settings → Secrets and variables → Actions:
- `BSKY_HANDLE` och `BSKY_APP_PASSWORD` (Bluesky → Inställningar → Privacy and security → App passwords)
- `REDDIT_CLIENT_ID` och `REDDIT_CLIENT_SECRET`, om du har dem

## Larm under börstid (push till mobilen)

`watch.py` körs av GitHub var 30:e minut på vardagar mellan 08:00 och 22:30 svensk tid, och var tredje timme på helger (för krypto). Den läser nattens setups, hämtar dagens 5-minutersdata och skickar en push-notis när:
- **TRIGGER:** priset passerar triggern (köp över / sälj under) inom 3 handelsdagar.
- **OGILTIG:** priset når ogiltignivån.
- **BÄTTRE LÄGE:** en setup med för dålig vinst/risk har rekylerat till nivån där vinst/risk blir 2.
- **NIVÅ NÅDD:** ett instrument som närmade sig ett starkt stöd eller motstånd har nått det.

Varje larm skickas bara en gång. De sparas i `docs/alerts_log.json` och visas under fliken Loggbok.

**Så kopplar du in mobilen (gratis):**
1. Installera appen **ntfy** (iOS eller Android).
2. Prenumerera på ett ämne med ett svårgissat namn, till exempel `jesper-skanner-7k2q9x`. Alla som känner till namnet kan läsa notiserna.
3. I GitHub, under repot → Settings → Secrets and variables → Actions: lägg in secret `NTFY_TOPIC` med samma namn.
4. Valfritt: lägg in variabeln `PAGE_URL` med sidans adress, så att du kommer direkt till rätt instrument när du trycker på en notis.

## Morgonanalys med nyheter (Claude)

En schemalagd Claude-uppgift körs vardagar 07:41. Den läser `docs/top10.md` och `docs/top10.json` från repot, söker nyheter och kommande händelser för varje setup och bedömer om nyhetsläget stöder eller motsäger den tekniska bilden. Resultatet hamnar i fliken "🎯 Skanner" i dokumentet "Aktierapporter", och "Bäst just nu" kommer som push-notis. Repot måste heta `vandningsskanner` och GitHub måste vara kopplat i claude.ai.

## Backtest och loggbok

- **Fungerar det?** Varje historisk setup testas med entry på stängningen, stop på ogiltignivån och mål på mål 1 inom 20 dagar. Fliken visar hur ofta målet nåddes, snitt-R och om högre kvalitet faktiskt ger bättre utfall.
- **Loggbok:** varje ny setup sparas i `docs/setup_log.csv` och följs upp automatiskt.

## Filer

| Fil | Innehåll |
|---|---|
| `scanner/config.py` | Vilka instrument som skannas. Ändra här. |
| `scanner/setups.py` | Vändningslogiken och gränsvärdena (överst i filen) |
| `scanner/analysis.py` | Stöd och motstånd, candlemönster |
| `scanner/indicators.py` | 85 indikatorer, visas som kontext |
| `scanner/backtest.py` | Backtest |
| `run.py` | Kör allt och bygger `docs/index.html` |
| `.github/workflows/daily-scan.yml` | Kör skanningen 01:30 varje natt |

## Köra

```
pip install -r requirements.txt
python run.py          # riktig data från Yahoo Finance
python run.py --demo   # påhittad data
```

## Begränsningar

- Dagsdata från Yahoo Finance, som är gratis men inofficiell.
- Backtestet tar inte med avgifter och spread. Entry på stängningen är något optimistiskt jämfört med att gå in nästa morgon.
- Market Liberator ingår inte, eftersom formeln inte är publik.

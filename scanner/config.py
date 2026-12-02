"""Vilka instrument som skannas. Yahoo Finance-tickers (svenska aktier slutar på .ST).
Lägg till eller ta bort rader fritt. Tickers som inte går att hämta hoppas över och listas i loggen."""

_SE = """ABB.ST ABB|ADDT-B.ST Addtech B|ALFA.ST Alfa Laval|ALIV-SDB.ST Autoliv SDB|ASSA-B.ST Assa Abloy B|AZN.ST AstraZeneca|
ATCO-A.ST Atlas Copco A|AXFO.ST Axfood|BALD-B.ST Balder B|BEIJ-B.ST Beijer Ref B|BILL.ST Billerud|BOL.ST Boliden|CAST.ST Castellum|
ELUX-B.ST Electrolux B|EPI-A.ST Epiroc A|EQT.ST EQT|ERIC-B.ST Ericsson B|ESSITY-B.ST Essity B|EVO.ST Evolution|FABG.ST Fabege|
GETI-B.ST Getinge B|HEXA-B.ST Hexagon B|HM-B.ST H&M B|HOLM-B.ST Holmen B|HUSQ-B.ST Husqvarna B|INDU-C.ST Industrivärden C|
INVE-B.ST Investor B|KINV-B.ST Kinnevik B|LATO-B.ST Latour B|LIFCO-B.ST Lifco B|LUND-B.ST Lundbergföretagen B|NDA-SE.ST Nordea|
NIBE-B.ST Nibe B|SAAB-B.ST Saab B|SAGA-B.ST Sagax B|SAND.ST Sandvik|SCA-B.ST SCA B|SEB-A.ST SEB A|SECU-B.ST Securitas B|
SHB-A.ST Handelsbanken A|SINCH.ST Sinch|SKA-B.ST Skanska B|SKF-B.ST SKF B|SSAB-A.ST SSAB A|SWED-A.ST Swedbank A|SOBI.ST Sobi|
TEL2-B.ST Tele2 B|TELIA.ST Telia|TREL-B.ST Trelleborg B|VOLV-B.ST Volvo B|WALL-B.ST Wallenstam B|WIHL.ST Wihlborgs|INDT.ST Indutrade|
AAK.ST AAK|AFRY.ST AFRY|ARJO-B.ST Arjo B|AZA.ST Avanza|NYF.ST Nyfosa|PEAB-B.ST Peab B|NCC-B.ST NCC B|MYCR.ST Mycronic|
THULE.ST Thule|BRAV.ST Bravida|DOM.ST Dometic|VITR.ST Vitrolife|HPOL-B.ST Hexpol B|INWI.ST Inwido|LAGR-B.ST Lagercrantz B|
NOLA-B.ST Nolato B|SYSR.ST Systemair|CLAS-B.ST Clas Ohlson B|MTRS.ST Munters|BETS-B.ST Betsson B|CAMX.ST Camurus|
EMBRAC-B.ST Embracer B|STOR-B.ST Storskogen B|SIVE.ST Sivers Semiconductors|BEAMMW-B.ST BeammWave B"""

_US = """AAPL Apple|MSFT Microsoft|NVDA Nvidia|AMZN Amazon|GOOGL Alphabet|META Meta|TSLA Tesla|AVGO Broadcom|AMD AMD|NFLX Netflix|
PLTR Palantir|ORCL Oracle|MU Micron|TSM TSMC|JPM JPMorgan|V Visa|LLY Eli Lilly|COST Costco|COIN Coinbase|MSTR Strategy|
BRK-B Berkshire Hathaway|UNH UnitedHealth|XOM Exxon Mobil|JNJ Johnson & Johnson|WMT Walmart|MA Mastercard|PG Procter & Gamble|
HD Home Depot|CVX Chevron|MRK Merck|ABBV AbbVie|KO Coca-Cola|PEP PepsiCo|BAC Bank of America|ADBE Adobe|CRM Salesforce|
CSCO Cisco|ACN Accenture|TMO Thermo Fisher|MCD McDonald's|ABT Abbott|DHR Danaher|LIN Linde|WFC Wells Fargo|DIS Disney|
INTC Intel|QCOM Qualcomm|TXN Texas Instruments|AMGN Amgen|IBM IBM|CAT Caterpillar|GE GE Aerospace|GS Goldman Sachs|
MS Morgan Stanley|BA Boeing|HON Honeywell|UPS UPS|NOW ServiceNow|INTU Intuit|ISRG Intuitive Surgical|BKNG Booking|
SBUX Starbucks|PFE Pfizer|T AT&T|VZ Verizon|CMCSA Comcast|NKE Nike|LOW Lowe's|UBER Uber|ABNB Airbnb|SHOP Shopify|
SNOW Snowflake|PANW Palo Alto Networks|CRWD CrowdStrike|ANET Arista Networks|LRCX Lam Research|AMAT Applied Materials|
KLAC KLA|ASML ASML|ARM Arm Holdings|SMCI Super Micro|MRVL Marvell|DELL Dell|HOOD Robinhood|SOFI SoFi|RBLX Roblox|
NET Cloudflare|DDOG Datadog|ZS Zscaler|MDB MongoDB|TTD The Trade Desk|LULU Lululemon|DE Deere|RTX RTX|LMT Lockheed Martin|
NOC Northrop Grumman|GD General Dynamics|SPGI S&P Global|BLK BlackRock|SCHW Charles Schwab|AXP American Express|PYPL PayPal|
XYZ Block|VRT Vertiv|IONQ IonQ|RKLB Rocket Lab|APP AppLovin"""


def _parse(txt):
    out = {}
    for item in txt.replace("\n", "").split("|"):
        item = item.strip()
        if item:
            tk, name = item.split(" ", 1)
            out[tk] = name
    return out


UNIVERSE = {
    "Krypto": {"BTC-USD": "Bitcoin", "ETH-USD": "Ethereum"},
    "Sverige": _parse(_SE),
    "USA": _parse(_US),
}

# Jämförelseindex för relativ styrka och marknadsfilter
BENCH = {"Sverige": "^OMX", "USA": "SPY", "Krypto": "BTC-USD"}

HISTORY = "6y"          # historik för beräkningar och backtest
CHART_BARS = 180        # antal dagar som visas i grafen
TOP_N = 10              # antal setups som visas överst

SOCIAL_MAX = 80        # max antal instrument som får sociala medier-statistik per körning

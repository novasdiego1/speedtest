"""Configuración del bot de market making (todo se puede cambiar por variables de entorno)."""
import calendar
import os


def _f(name, default):
    return float(os.environ.get(name, default))


# Modo: 'paper' (simulación, por defecto) o 'live' (órdenes reales).
MODE = os.environ.get("MODE", "paper").lower()
# Para operar en real hacen falta LAS DOS cosas: MODE=live y CONFIRM_LIVE=si
CONFIRM_LIVE = os.environ.get("CONFIRM_LIVE", "").lower() in ("si", "sí", "yes")

CAPITAL = _f("CAPITAL", 300)              # USD totales a comprometer
MAX_MARKETS = int(_f("MAX_MARKETS", 4))   # mercados simultáneos
MAX_MIN_SIZE = _f("MAX_MIN_SIZE", 120)    # descartar mercados cuyo tamaño mínimo de recompensa sea mayor
MIN_RATE = _f("MIN_RATE", 15)             # USD/día mínimo de recompensa del mercado
MIN_DAYS_TO_END = _f("MIN_DAYS_TO_END", 7)
OFFSET_FRAC = _f("OFFSET_FRAC", 0.35)     # distancia al medio como fracción del spread máximo
INV_CAP_MULT = _f("INV_CAP_MULT", 2.0)    # tope de inventario = múltiplo del tamaño mínimo

# Freno: si el medio se mueve más que FRENO_MOVE_FRAC * spread máximo en FRENO_WIN s, pausa FRENO_PAUSE s
FRENO_WIN = _f("FRENO_WIN", 1800)
FRENO_MOVE_FRAC = _f("FRENO_MOVE_FRAC", 1.0)
FRENO_PAUSE = _f("FRENO_PAUSE", 7200)

DAILY_STOP = _f("DAILY_STOP", -15)        # USD: si el día va peor, se apaga hasta el siguiente día UTC
TOTAL_STOP = _f("TOTAL_STOP", -50)        # USD: si el total va peor, se apaga del todo

LOOP_SEC = _f("LOOP_SEC", 3)              # refresco del libro y de las órdenes
RESELECT_SEC = _f("RESELECT_SEC", 6 * 3600)
END_TS = int(_f("END_TS", calendar.timegm((2026, 12, 29, 0, 0, 0))))  # fin de la corrida en papel
DATA_DIR = os.environ.get("DATA_DIR", "bot_data")

# Mercados con anuncios o eventos programados: alto riesgo de salto (lección de TIME Person of the Year)
EXCLUDE_KW = [
    "person of the year", "award", "oscar", "grammy", "emmy", "golden globe", "nobel", "ballon",
    "time 100", "most streamed", "spotify", "billboard", "box office", "opening weekend", "domestic opening",
    "gross", "rotten tomatoes", "release",
    "election", "vote", "votes", "primary", "nominee", "nomination", "poll", "approval rating",
    "announce", "cpi", "inflation", "fomc", "fed ", "interest rate", "jobs report", "unemployment",
    "gdp", "tariff", "rental price", "h100", "h200", "b200", "gpu", "earnings", "verdict", "ruling",
    "court", "debate", "speech", "veto", " bill", "signed into law", "senate", "congress", "executive order", "say ", "says", "tweet", "post on", "mention", " vs ", " vs. ",
    "win the", "game", "match", "up or down", "price of bitcoin", "bitcoin above", "ethereum above",
]

# Credenciales (solo modo real). Se leen del entorno, nunca se escriben en archivos.
PRIVATE_KEY = os.environ.get("POLYMARKET_PRIVATE_KEY", "")
WALLET = os.environ.get("POLYMARKET_WALLET", "")  # dirección que tiene las posiciones (para reconciliar)

CLOB = "https://clob.polymarket.com"
GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com"
WS_URL = "wss://ws-subscriptions-clob.polymarket.com/ws/market"
C_SINGLE = 3.0

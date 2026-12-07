#!/usr/bin/env python3
"""
Estudio de eventos: ¿los cambios bruscos de probabilidad en Polymarket
anticipan movimientos de BTC?

Hipótesis: cuando la probabilidad de un evento macro/cripto (Fed, recesión,
aranceles, regulación cripto...) cambia de golpe en Polymarket, BTC se mueve
después en la dirección esperada, con retraso.

Qué hace:
  1. Baja eventos de Polymarket (Gamma API) y filtra mercados por palabras clave.
  2. Baja el historial horario de probabilidad del "Yes" (CLOB prices-history).
  3. Detecta shocks: cambio >= umbral en N horas.
  4. Baja velas de 1h de BTCUSDT (Binance).
  5. Mide el retorno de BTC ANTES y DESPUÉS de cada shock, con signo según
     si el evento es alcista o bajista para BTC.
  6. Compara contra el azar, separa en mitad de entrenamiento y mitad de
     prueba (out-of-sample) y simula una estrategia simple con comisiones.

Uso:
  pip install requests pandas numpy
  python polymarket_btc_study.py
  python polymarket_btc_study.py --start 2024-06-01 --threshold 0.10 --window 2

Salida (carpeta ./resultados):
  shocks.csv     cada shock por mercado
  eventos.csv    shocks agrupados por hora, con retornos de BTC
  resumen.csv    tabla de resultados por horizonte
  y un resumen en consola. Pégamelo y lo interpretamos.
"""

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    import requests
except ImportError:  # el análisis offline (tests) no necesita requests
    requests = None

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
BINANCE_BASES = ["https://data-api.binance.vision", "https://api.binance.com"]

HOUR = 3600

# (nombre, regex sobre la pregunta, signo si "Yes" es alcista(+1)/bajista(-1) para BTC, ¿se invierte con palabras como "end/lower/remove"?)
CATEGORIES = [
    ("fed_recorte",
     r"\b(cut|cuts|decrease|decreases|lower|lowers|reduce|reduces)\b[^?]*\b(rate|rates|bps|interest)\b",
     +1, False),
    ("fed_subida",
     r"\b(hike|hikes|increase|increases|raise|raises)\b[^?]*\b(rate|rates|bps|interest)\b",
     -1, False),
    ("recesion", r"\brecession\b", -1, True),
    ("aranceles", r"\btariffs?\b", -1, True),
    ("cierre_gobierno", r"\bshutdown\b", -1, True),
    ("cripto_regulacion",
     r"\betf\b|strategic (bitcoin|crypto|btc) reserve|\bclarity act\b|market structure (bill|act)"
     r"|stablecoin (bill|act|legislation)|\bgenius act\b|crypto (bill|legislation)",
     +1, True),
]
FLIP_WORDS = r"\b(end|ends|ended|lower|lowers|reduce|reduces|remove|removes|removed|lift|lifts|lifted|cancel|cancels|pause|paused|drop|drops|dropped|reject|rejects|rejected|deny|denies|denied|delay|delays|delayed|avoid|avoids|repeal|repealed)\b"
# Mercados sobre el precio de cripto: son derivados de BTC, meterlos sería circular
EXCLUDE = r"\b(bitcoin|btc|ethereum|eth|solana|sol|xrp|doge|crypto)\b[^?]*\b(above|below|reach|reaches|hit|hits|price|up or down|dip|dips|high|low|ath|all[- ]time)\b|\$\d"


def classify(question):
    """Devuelve (categoria, signo) o (None, 0)."""
    q = question.lower()
    if re.search(EXCLUDE, q):
        return None, 0
    for name, rx, sign, flippable in CATEGORIES:
        if re.search(rx, q):
            if flippable and re.search(FLIP_WORDS, q):
                sign = -sign
            return name, sign
    return None, 0


# ----------------------------------------------------------------------------
# Red y caché
# ----------------------------------------------------------------------------

def get_json(url, params=None, retries=4, sleep=0.15):
    if requests is None:
        raise RuntimeError("Falta 'requests': pip install requests")
    last = None
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=30,
                             headers={"User-Agent": "pm-btc-study/1.0"})
            time.sleep(sleep)
            if r.status_code == 429:
                time.sleep(2 * (i + 1))
                continue
            if r.status_code >= 400:
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code in (400, 403, 404, 422, 451):
                    return None
                time.sleep(1 + i)
                continue
            return r.json()
        except Exception as e:  # noqa: BLE001
            last = str(e)
            time.sleep(1 + i)
    print(f"  ! fallo {url} {params}: {last}", file=sys.stderr)
    return None


def cached(path, fn):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    data = fn()
    if data is not None:
        with open(path, "w") as f:
            json.dump(data, f)
    return data


def iso_to_ts(s):
    if not s:
        return None
    try:
        return int(pd.Timestamp(s).tz_convert("UTC").timestamp()) if pd.Timestamp(s).tzinfo \
            else int(pd.Timestamp(s, tz="UTC").timestamp())
    except Exception:  # noqa: BLE001
        return None


# ----------------------------------------------------------------------------
# Descarga
# ----------------------------------------------------------------------------

def fetch_events(start_iso, min_event_volume, max_pages, cache_dir):
    def _do():
        out = []
        for closed in ("true", "false"):
            offset = 0
            use_order = True
            for _ in range(max_pages):
                params = {"limit": 100, "offset": offset, "closed": closed,
                          "end_date_min": start_iso, "volume_min": min_event_volume}
                if use_order:
                    params.update({"order": "volume", "ascending": "false"})
                data = get_json(f"{GAMMA}/events", params)
                if data is None and use_order:
                    use_order = False  # por si 'order' no es válido
                    continue
                if not data:
                    break
                out.extend(data)
                offset += 100
                print(f"  eventos ({'cerrados' if closed == 'true' else 'abiertos'}): {len(out)}")
        return out
    return cached(os.path.join(cache_dir, f"events_{start_iso[:10]}_{int(min_event_volume)}.json"), _do)


def select_markets(events, min_market_volume, start_ts):
    seen, rows = set(), []
    for ev in events:
        for m in ev.get("markets", []) or []:
            q = m.get("question") or ""
            cat, sign = classify(q)
            if not cat:
                continue
            try:
                vol = float(m.get("volumeNum") or m.get("volume") or 0)
            except (TypeError, ValueError):
                vol = 0
            if vol < min_market_volume:
                continue
            try:
                tokens = json.loads(m.get("clobTokenIds") or "[]")
                outcomes = json.loads(m.get("outcomes") or "[]")
            except (TypeError, ValueError):
                continue
            outs = [str(o).strip().lower() for o in outcomes]
            if "yes" not in outs or len(tokens) != len(outs):
                continue
            tok = tokens[outs.index("yes")]
            if tok in seen:
                continue
            seen.add(tok)
            m_start = iso_to_ts(m.get("startDate")) or start_ts
            m_end = iso_to_ts(m.get("endDate")) or int(time.time())
            rows.append({"token": tok, "question": q, "category": cat, "sign": sign,
                         "volume": vol, "start_ts": max(m_start, start_ts),
                         "end_ts": m_end, "closed": bool(m.get("closed"))})
    return pd.DataFrame(rows)


def fetch_history(token, start_ts, end_ts, cache_dir):
    def _do():
        h = get_json(f"{CLOB}/prices-history", {"market": token, "interval": "max", "fidelity": 60})
        pts = (h or {}).get("history", []) or []
        if len(pts) >= 24:
            return pts
        # Mercados resueltos a veces devuelven vacío con interval=max: pedir por tramos
        pts, s, step = [], start_ts, 14 * 86400
        stop = min(end_ts + 2 * 86400, int(time.time()))
        while s < stop:
            e = min(s + step, stop)
            h = get_json(f"{CLOB}/prices-history",
                         {"market": token, "startTs": s, "endTs": e, "fidelity": 60})
            pts += (h or {}).get("history", []) or []
            s = e
        return pts
    return cached(os.path.join(cache_dir, f"hist_{token[:40]}.json"), _do) or []


def fetch_btc(start_ts, end_ts, cache_dir):
    path = os.path.join(cache_dir, f"btc_1h_{start_ts}.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        if df["close_ts"].max() >= end_ts - 3 * HOUR:
            return df
    rows = []
    for base in BINANCE_BASES:
        rows, cur = [], start_ts * 1000
        ok = True
        while cur < end_ts * 1000:
            data = get_json(f"{base}/api/v3/klines",
                            {"symbol": "BTCUSDT", "interval": "1h", "startTime": cur, "limit": 1000})
            if data is None:
                ok = False
                break
            if not data:
                break
            rows.extend(data)
            cur = data[-1][0] + HOUR * 1000
            if len(rows) % 5000 < 1000:
                print(f"  velas BTC: {len(rows)}")
        if ok and rows:
            break
    if rows:
        df = pd.DataFrame(rows).iloc[:, :5]
        df.columns = ["open_ms", "open", "high", "low", "close"]
        df["close_ts"] = (df["open_ms"] // 1000 + HOUR).astype(int)
        df["close"] = df["close"].astype(float)
    else:
        # Binance bloquea algunas regiones (p.ej. servidores en EE.UU.): usar Coinbase
        print("  Binance no respondió, usando Coinbase BTC-USD...")
        cb, s = [], start_ts
        while s < end_ts:
            e = min(s + 300 * HOUR, end_ts)
            data = get_json("https://api.exchange.coinbase.com/products/BTC-USD/candles",
                            {"granularity": 3600,
                             "start": datetime.fromtimestamp(s, timezone.utc).isoformat(),
                             "end": datetime.fromtimestamp(e, timezone.utc).isoformat()})
            if data is None:
                raise RuntimeError("No pude bajar velas de BTC ni de Binance ni de Coinbase.")
            cb += [(int(c[0]) + HOUR, float(c[4])) for c in data]
            s = e
            if len(cb) % 6000 < 300:
                print(f"  velas BTC: {len(cb)}")
        df = pd.DataFrame(cb, columns=["close_ts", "close"])
    df = df[["close_ts", "close"]].drop_duplicates("close_ts").sort_values("close_ts")
    df.to_csv(path, index=False)
    return df


# ----------------------------------------------------------------------------
# Análisis (funciones puras, testeables sin red)
# ----------------------------------------------------------------------------

def build_prob_series(points):
    """points: [{'t': unix, 'p': prob}] -> Series horaria indexada por FIN de hora (unix)."""
    if not points:
        return pd.Series(dtype=float)
    df = pd.DataFrame(points)
    df = df.dropna(subset=["t", "p"])
    df["t"] = df["t"].astype(float).astype(int)
    df["p"] = df["p"].astype(float)
    df = df.sort_values("t")
    df["bucket_end"] = (df["t"] // HOUR) * HOUR + HOUR
    s = df.groupby("bucket_end")["p"].last()
    full = pd.RangeIndex(int(s.index.min()), int(s.index.max()) + HOUR, HOUR)
    return s.reindex(full).ffill()


def detect_shocks(series, end_ts, sign, threshold=0.08, window=1,
                  min_hours_before_end=6, cooldown=12):
    """Devuelve lista de dicts con shocks en un mercado."""
    if len(series) <= window:
        return []
    prev = series.shift(window)
    dp = series - prev
    out, last_t = [], -10**12
    for t, d in dp.items():
        if pd.isna(d) or abs(d) < threshold:
            continue
        p0, p1 = prev.loc[t], series.loc[t]
        if not (0.03 < p0 < 0.97) or not (0.02 < p1 < 0.98):
            continue  # evita mercados casi resueltos y saltos de resolución
        if end_ts and t > end_ts - min_hours_before_end * HOUR:
            continue
        if t - last_t < cooldown * HOUR:
            continue
        last_t = t
        out.append({"t": int(t), "p_before": float(p0), "p_after": float(p1),
                    "dp": float(d), "direction": int(np.sign(d)) * sign})
    return out


def aggregate_by_hour(shocks_df):
    """Junta shocks simultáneos (p.ej. varios mercados de la Fed a la vez) en un solo evento."""
    if shocks_df.empty:
        return shocks_df
    g = shocks_df.assign(w=shocks_df["direction"] * shocks_df["dp"].abs())
    ev = g.groupby("t").agg(score=("w", "sum"), n_markets=("token", "nunique"),
                            categories=("category", lambda x: ",".join(sorted(set(x))))).reset_index()
    ev["D"] = np.sign(ev["score"]).astype(int)
    return ev[ev["D"] != 0].sort_values("t").reset_index(drop=True)


def add_btc_returns(events, btc, pre=(1, 4, 24), post=(1, 4, 12, 24)):
    px = pd.Series(np.log(btc["close"].values), index=btc["close_ts"].values)
    ev = events.copy()

    def lr(a, b):
        va, vb = px.get(a), px.get(b)
        return np.nan if va is None or vb is None else vb - va

    for h in pre:
        ev[f"pre_{h}h"] = [lr(t - h * HOUR, t) for t in ev["t"]]
    for h in post:
        ev[f"post_{h}h"] = [lr(t, t + h * HOUR) for t in ev["t"]]
        # entrando 1h tarde (más realista si no estás mirando en tiempo real)
        ev[f"post_{h}h_lag1"] = [lr(t + HOUR, t + (h + 1) * HOUR) for t in ev["t"]]
    return ev


def _stats(x, rng):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 5:
        return dict(n=n, mean_bps=np.nan, t=np.nan, p=np.nan, hit=np.nan, ci_lo=np.nan, ci_hi=np.nan)
    m, sd = x.mean(), x.std(ddof=1)
    t = m / (sd / math.sqrt(n)) if sd > 0 else np.nan
    p = math.erfc(abs(t) / math.sqrt(2)) if not np.isnan(t) else np.nan
    boots = rng.choice(x, size=(2000, n), replace=True).mean(axis=1)
    return dict(n=n, mean_bps=m * 1e4, t=t, p=p, hit=(x > 0).mean(),
                ci_lo=np.percentile(boots, 2.5) * 1e4, ci_hi=np.percentile(boots, 97.5) * 1e4)


def simulate(ev, col, h, fee):
    """Trades no solapados: entra en la dirección D, sale a las h horas."""
    trades, busy_until = [], -1
    lag = HOUR if col.endswith("_lag1") else 0
    for _, r in ev.sort_values("t").iterrows():
        if np.isnan(r[col]) or r["t"] + lag < busy_until:
            continue
        trades.append(r["D"] * r[col] - fee)
        busy_until = r["t"] + lag + h * HOUR
    trades = np.array(trades)
    if len(trades) == 0:
        return dict(trades=0, total_pct=np.nan, mean_bps=np.nan, hit=np.nan)
    return dict(trades=len(trades), total_pct=(np.exp(trades.sum()) - 1) * 100,
                mean_bps=trades.mean() * 1e4, hit=(trades > 0).mean())


def summarize(ev, btc, fee=0.001, train_frac=0.6, seed=42):
    rng = np.random.default_rng(seed)
    px = np.log(btc.set_index("close_ts")["close"])
    split_t = ev["t"].quantile(train_frac) if len(ev) else 0
    rows = []
    cols = [c for c in ev.columns if c.startswith(("pre_", "post_"))]
    for col in cols:
        h = int(re.search(r"_(\d+)h", col).group(1))
        signed = ev["D"] * ev[col]
        s_all = _stats(signed, rng)
        s_tr = _stats(signed[ev["t"] <= split_t], rng)
        s_te = _stats(signed[ev["t"] > split_t], rng)
        uncond_abs = px.diff(h).abs().mean()
        cond_abs = ev[col].abs().mean()
        row = {"ventana": col, "n": s_all["n"],
               "media_bps": s_all["mean_bps"], "IC95_bps": f"[{s_all['ci_lo']:.1f}, {s_all['ci_hi']:.1f}]",
               "t": s_all["t"], "p": s_all["p"], "aciertos": s_all["hit"],
               "train_bps": s_tr["mean_bps"], "train_t": s_tr["t"],
               "test_bps": s_te["mean_bps"], "test_t": s_te["t"],
               "mov_abs_vs_normal": cond_abs / uncond_abs if uncond_abs else np.nan}
        if col.startswith("post_"):
            sim = simulate(ev, col, h, fee)
            row.update({"trades": sim["trades"], "neto_total_pct": sim["total_pct"],
                        "neto_media_bps": sim["mean_bps"], "neto_aciertos": sim["hit"]})
        rows.append(row)
    return pd.DataFrame(rows)


def verdict(summary):
    post = summary[summary["ventana"].str.match(r"post_\d+h$")]
    pre = summary[summary["ventana"].str.match(r"pre_(4|24)h$")]
    good = post[(post["train_t"] > 2) & (post["test_t"] > 2) & (post["neto_media_bps"] > 0)]
    lead = pre[pre["t"].abs() > 2]
    lines = []
    if not good.empty:
        lines.append("SEÑAL PROMETEDORA en: " + ", ".join(good["ventana"])
                     + ". Aguanta en entrenamiento y en prueba, y deja ganancia neta. Siguiente paso: paper trading.")
    else:
        lines.append("SIN EVIDENCIA SÓLIDA: ninguna ventana posterior es significativa en ambas mitades con ganancia neta.")
    if not lead.empty:
        lines.append("Ojo: BTC ya se movía ANTES del shock en " + ", ".join(lead["ventana"])
                     + " (Polymarket podría ir detrás del precio, no delante).")
    weak = post[(post["t"] > 2) & ~post["ventana"].isin(good["ventana"])]
    if not weak.empty:
        lines.append("Pistas débiles (significativas en total pero no robustas): " + ", ".join(weak["ventana"]))
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2024-01-01", help="fecha inicio (UTC)")
    ap.add_argument("--threshold", type=float, default=0.08, help="cambio mínimo de probabilidad (0.08 = 8 puntos)")
    ap.add_argument("--window", type=int, default=1, help="horas en las que se mide el cambio")
    ap.add_argument("--min-event-volume", type=float, default=250_000)
    ap.add_argument("--min-market-volume", type=float, default=100_000)
    ap.add_argument("--max-pages", type=int, default=30, help="páginas de 100 eventos por estado")
    ap.add_argument("--max-markets", type=int, default=400)
    ap.add_argument("--fee", type=float, default=0.001, help="costo ida y vuelta (0.001 = 0.1%%)")
    ap.add_argument("--out", default="resultados")
    ap.add_argument("--cache", default="cache_datos")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.cache, exist_ok=True)
    start_ts = int(pd.Timestamp(a.start, tz="UTC").timestamp())
    now_ts = int(time.time())
    start_iso = pd.Timestamp(a.start, tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")

    print("1/4 Bajando eventos de Polymarket...")
    events = fetch_events(start_iso, a.min_event_volume, a.max_pages, a.cache) or []
    markets = select_markets(events, a.min_market_volume, start_ts)
    if markets.empty:
        sys.exit("No encontré mercados que coincidan. Baja --min-market-volume o revisa la conexión.")
    markets = markets.sort_values("volume", ascending=False).head(a.max_markets)
    print(f"   {len(markets)} mercados seleccionados:")
    print(markets.groupby("category").size().to_string())

    print("2/4 Bajando historial de probabilidades...")
    all_shocks = []
    for i, m in enumerate(markets.itertuples(), 1):
        pts = fetch_history(m.token, m.start_ts, m.end_ts, a.cache)
        s = build_prob_series(pts)
        s = s[s.index >= start_ts]
        for sh in detect_shocks(s, m.end_ts, m.sign, a.threshold, a.window):
            sh.update({"token": m.token, "question": m.question, "category": m.category})
            all_shocks.append(sh)
        if i % 25 == 0:
            print(f"   {i}/{len(markets)} mercados, {len(all_shocks)} shocks")
    shocks = pd.DataFrame(all_shocks)
    if shocks.empty:
        sys.exit("No hubo shocks con ese umbral. Prueba --threshold 0.05")
    shocks.to_csv(os.path.join(a.out, "shocks.csv"), index=False)

    print("3/4 Bajando velas de BTC...")
    btc = fetch_btc(start_ts - 2 * 86400, now_ts, a.cache)

    print("4/4 Analizando...")
    ev = aggregate_by_hour(shocks)
    ev = ev[ev["t"] + 24 * HOUR <= btc["close_ts"].max()]
    ev = add_btc_returns(ev, btc)
    ev["fecha_utc"] = pd.to_datetime(ev["t"], unit="s", utc=True)
    ev.to_csv(os.path.join(a.out, "eventos.csv"), index=False)

    summ = summarize(ev, btc, fee=a.fee)
    summ.to_csv(os.path.join(a.out, "resumen.csv"), index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    print("\n================ RESULTADOS ================")
    print(f"Mercados: {len(markets)} | shocks: {len(shocks)} | eventos únicos (por hora): {len(ev)}")
    print(f"Periodo: {a.start} -> {datetime.now(timezone.utc):%Y-%m-%d} | umbral {a.threshold:.0%} en {a.window}h | costo {a.fee:.2%}")
    print("Por categoría (shocks):")
    print(shocks.groupby("category").size().to_string())
    show = ["ventana", "n", "media_bps", "IC95_bps", "t", "aciertos", "train_t", "test_t",
            "mov_abs_vs_normal", "trades", "neto_media_bps", "neto_total_pct"]
    print(summ[show].round(3).to_string(index=False))
    print("\n" + verdict(summ))
    print("\nCómo leerlo: media_bps = retorno medio de BTC en la dirección predicha (100 bps = 1%).")
    print("t > 2 ≈ significativo. 'pre_' = antes del shock (si es fuerte, Polymarket va detrás).")
    print("mov_abs_vs_normal > 1 = BTC se mueve más de lo normal tras los shocks (aunque no se sepa la dirección).")
    print(f"Archivos en ./{a.out}/")


if __name__ == "__main__":
    main()

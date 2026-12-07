"""N2: el mismo partido en Kalshi y en Polymarket.

Empareja partidos (NBA/NFL/MLB/NHL/NCAA) por fecha y nombres de equipos.
  (i)  adelanto: ¿el cambio de la última hora en Kalshi predice el de Polymarket en la siguiente?
  (ii) convergencia: si Kalshi (punto medio bid/ask) y Polymarket difieren por más de un umbral
       antes del partido, comprar en Polymarket el lado que Kalshi ve barato y mantener hasta
       el resultado. Se opera solo en Polymarket. Costo 1 centavo. Clúster = partido.
"""
import re
import sys

import numpy as np
import pandas as pd

from common import cluster_stats, evaluate, show, splits

H, D = 3600, 86400
MON = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], 1)}


NBA = {"Atlanta": "Hawks", "Boston": "Celtics", "Brooklyn": "Nets", "Charlotte": "Hornets", "Chicago": "Bulls",
       "Cleveland": "Cavaliers", "Dallas": "Mavericks", "Denver": "Nuggets", "Detroit": "Pistons", "Golden State": "Warriors",
       "Houston": "Rockets", "Indiana": "Pacers", "Los Angeles C": "Clippers", "Los Angeles L": "Lakers", "Memphis": "Grizzlies",
       "Miami": "Heat", "Milwaukee": "Bucks", "Minnesota": "Timberwolves", "New Orleans": "Pelicans", "New York": "Knicks",
       "Oklahoma City": "Thunder", "Orlando": "Magic", "Philadelphia": "76ers", "Phoenix": "Suns", "Portland": "Trail Blazers",
       "Sacramento": "Kings", "San Antonio": "Spurs", "Toronto": "Raptors", "Utah": "Jazz", "Washington": "Wizards"}
NFL = {"Arizona": "Cardinals", "Atlanta": "Falcons", "Baltimore": "Ravens", "Buffalo": "Bills", "Carolina": "Panthers",
       "Chicago": "Bears", "Cincinnati": "Bengals", "Cleveland": "Browns", "Dallas": "Cowboys", "Denver": "Broncos",
       "Detroit": "Lions", "Green Bay": "Packers", "Houston": "Texans", "Indianapolis": "Colts", "Jacksonville": "Jaguars",
       "Kansas City": "Chiefs", "Las Vegas": "Raiders", "Los Angeles C": "Chargers", "Los Angeles R": "Rams", "Miami": "Dolphins",
       "Minnesota": "Vikings", "New England": "Patriots", "New Orleans": "Saints", "New York G": "Giants", "New York J": "Jets",
       "Philadelphia": "Eagles", "Pittsburgh": "Steelers", "San Francisco": "49ers", "Seattle": "Seahawks", "Tampa Bay": "Buccaneers",
       "Tennessee": "Titans", "Washington": "Commanders"}
ALIAS = {"sixers": "76ers", "blazers": "trail blazers", "wolves": "timberwolves", "niners": "49ers", "cavs": "cavaliers"}


def kal_games(km):
    km = km.copy()
    km["team"] = km["rules"].str.extract(r"If (?:the )?(.+?) wins?\b", flags=re.I)[0].str.strip()
    km["team"] = km["team"].fillna(km["yes_sub_title"])
    city = km["yes_sub_title"].fillna(km["team"]).str.strip()
    nick = [(NFL if "NFL" in ser else NBA).get(c) for c, ser in zip(city, km["series"])]
    km["team"] = [f"{c} {n}" if n else c for c, n in zip(city, nick)]
    d = km["event_ticker"].str.extract(r"-(\d{2})([A-Z]{3})(\d{2})")
    km["date"] = pd.to_datetime(dict(year=2000 + d[0].astype(float), month=d[1].map(MON), day=d[2].astype(float)), errors="coerce")
    return km.dropna(subset=["date", "team"])


def norm(s):
    t = re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).strip()
    t = ALIAS.get(t, t)
    return t.split()


def match(pm, km):
    pm = pm.copy()
    ref = pm["game_ts"].fillna(pm["end_ts"])
    pm["date"] = pd.to_datetime(ref - 5 * H, unit="s").dt.normalize()  # fecha en hora del Este aprox.
    byday = {d: g for d, g in km.groupby("date")}
    pairs = []
    for r in pm.itertuples():
        for dd in (0, -1, 1):
            g = byday.get(r.date + pd.Timedelta(days=dd))
            if g is None:
                continue
            for ev, eg in g.groupby("event_ticker"):
                if len(eg) != 2:
                    continue
                teams = eg["team"].tolist()
                o0, o1 = norm(r.outcome0), norm(r.outcome1)
                hit0 = [i for i, t in enumerate(teams) if o0 and all(w in norm(t) for w in o0)]
                hit1 = [i for i, t in enumerate(teams) if o1 and all(w in norm(t) for w in o1)]
                if len(hit0) == 1 and len(hit1) == 1 and hit0 != hit1:
                    k0 = eg.iloc[hit0[0]]
                    pairs.append({"token": r.token0, "won0": r.won0, "game_ts": r.game_ts if r.game_ts == r.game_ts else r.end_ts,
                                  "kticker": k0["ticker"], "kres": 1 if k0["result"] == "yes" else 0, "game": ev})
                    break
            else:
                continue
            break
    return pd.DataFrame(pairs)


def panel(pairs, pmp, kc):
    pmp = pmp.copy()
    pmp["h"] = ((pmp["t"] + H // 2) // H) * H  # los puntos de Polymarket vienen al inicio de la hora
    pm_h = pmp.sort_values("t").groupby(["token", "h"])["p"].last()
    kc = kc.copy()
    kc["mid"] = np.where(kc["bid"].notna() & kc["ask"].notna() & (kc["ask"] > 0), (kc["bid"] + kc["ask"]) / 2, kc["price"])
    kc["spread"] = kc["ask"] - kc["bid"]
    k_h = kc.set_index(["ticker", "t"])[["mid", "spread"]]
    rows = []
    for r in pairs.itertuples():
        try:
            a = pm_h.loc[r.token]
            b = k_h.loc[r.kticker]
        except KeyError:
            continue
        j = pd.DataFrame({"pm": a}).join(b, how="inner")
        if len(j) < 3:
            continue
        j = j.reindex(range(int(j.index.min()), int(j.index.max()) + H, H)).ffill(limit=1)
        j["token"], j["game"], j["won0"], j["game_ts"] = r.token, r.game, r.won0, r.game_ts
        rows.append(j.reset_index().rename(columns={"index": "h"}))
    return pd.concat(rows) if rows else pd.DataFrame()


def main(data="/home/claude/data2/sports"):
    km = pd.read_csv(f"{data}/kalshi_markets.csv.gz")
    kc = pd.read_csv(f"{data}/kalshi_candles.csv.gz")
    pm = pd.read_csv(f"{data}/pm_markets.csv.gz")
    pmp = pd.read_csv(f"{data}/pm_prices.csv.gz")
    k = kal_games(km)
    pairs = match(pm, k)
    print(f"N2 | Kalshi mercados: {len(km)} | Polymarket partidos: {len(pm)} | emparejados: {len(pairs)}")
    if pairs.empty:
        return
    agree = (pairs["won0"] == pairs["kres"]).mean()
    print(f"control de emparejamiento: mismo ganador en ambos {agree:.1%} (debe ser ~100%)")
    pairs = pairs[pairs["won0"] == pairs["kres"]]
    P = panel(pairs, pmp, kc)
    P = P[P["h"] <= P["game_ts"] - H]  # solo antes del partido
    P = P.dropna(subset=["pm", "mid"])
    print(f"horas emparejadas antes del partido: {len(P):,} | diferencia media |K-P|: {(P['mid']-P['pm']).abs().mean():.3f} "
          f"| spread medio Kalshi: {P['spread'].mean():.3f}")
    # (i) adelanto
    P = P.sort_values(["token", "h"])
    g = P.groupby("token")
    P["dK"] = g["mid"].diff()
    P["dP"] = g["pm"].diff()
    P["dP_next"] = g["pm"].shift(-1) - P["pm"]
    P["dK_next"] = g["mid"].shift(-1) - P["mid"]
    for a, b in (("dK", "dP_next"), ("dP", "dK_next")):
        x = P[[a, b, "h", "game"]].dropna()
        x = x[x[a].abs() >= 0.02]
        s = cluster_stats(np.sign(x[a]) * x[b], x["game"])
        print(f"  adelanto {a}->{b}: n={s['n']} media {s['mean']*100:+.2f} pts t={s['t']:.2f}")
    # (ii) convergencia
    cfgs = {}
    for thr in (0.02, 0.04, 0.06):
        for win in ("todo", "6h"):
            x = P.copy()
            if win == "6h":
                x = x[x["h"] >= x["game_ts"] - 6 * H]
            x = x[(x["mid"] - x["pm"]).abs() >= thr]
            x = x.sort_values("h").groupby("token").head(1)  # una apuesta por partido
            buy0 = (x["mid"] > x["pm"]).values
            price = np.where(buy0, x["pm"], 1 - x["pm"]) + 0.01
            win_ = np.where(buy0, x["won0"], 1 - x["won0"])
            cfgs[f"dif>={thr:.2f} {win}"] = pd.DataFrame({"time": x["h"].values, "ret": win_ / price - 1, "cluster": x["game"].values})
    tab, w = evaluate(cfgs, "N2")
    show(tab)
    if w is None:
        print("N2: ninguna configuración pasa entrenamiento + validación.")
        return
    print(f"N2 candidata: {w['config']} | holdout {w['hold_media%']:.2f}% t={w['hold_t']:.2f} k={w['hold_k']}")
    print("N2 VALE LA PENA" if (w["hold_media%"] >= 3 and w["hold_t"] >= 2) else "N2: no alcanza el umbral (>=3% por apuesta, t>=2).")


if __name__ == "__main__":
    main(*(sys.argv[1:]))

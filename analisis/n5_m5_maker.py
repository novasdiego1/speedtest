"""N5: modelo combinado en velas de 5 minutos con órdenes límite (maker).

Top 20, últimos 12 meses. Cada hora (12 velas) el modelo predice el retorno en exceso
de la hora siguiente. Long 3 mejores / short 3 peores, pero entrando con orden límite
a 2 pb del cierre: solo se ejecuta si el precio la toca en los 15 minutos siguientes
(si no, no hay operación). Salida a mercado 1 hora después de la decisión.
Comisiones Hyperliquid: maker 0.015% + taker 0.045%. Walk-forward mensual.
Partición: 6 meses entrenamiento inicial, 2 meses validación, 4 meses holdout.
Vale la pena si en holdout neto >= 20%/año con t >= 2 y positivo en validación.
"""
import math
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

M5 = 300
STEP = 12          # decisión cada hora
HZN = 12           # horizonte 1h
FILL_BARS = 3      # 15 min para que se llene la orden límite
OFF = 0.0002       # 2 pb
FEE_MAKER, FEE_TAKER = 0.00015, 0.00045
D = 86400


def load(data):
    c = pd.read_csv(f"{data}/binance_5m.csv.gz")
    piv = lambda col: c.pivot_table(index="close_ts", columns="sym", values=col)  # noqa: E731
    close, high, low, qv, tb, n = (piv(x) for x in ("close", "high", "low", "quote_volume", "taker_buy_quote", "trades"))
    idx = pd.RangeIndex(int(close.index.min()), int(close.index.max()) + M5, M5)
    return [x.reindex(idx) for x in (close, high, low, qv, tb, n)]


def features(close, high, low, qv, tb, n):
    lc = np.log(close)
    r = {k: lc - lc.shift(k) for k in (1, 3, 12, 48, 288)}
    mkt = {k: v.mean(axis=1) for k, v in r.items()}
    lqv = np.log(qv.replace(0, np.nan))
    tr = tb / qv
    F = {**{f"r{k}": v for k, v in r.items()},
         **{f"x{k}": r[k].sub(mkt[k], axis=0) for k in (3, 12, 48)},
         "volz": lqv - lqv.shift(1).rolling(288, min_periods=100).mean(),
         "vol12": lqv.rolling(12).mean() - lqv.shift(12).rolling(288, min_periods=100).mean(),
         "taker": tr - tr.shift(1).rolling(288, min_periods=100).mean(),
         "taker12": tr.rolling(12).mean() - 0.5,
         "rng": np.log(high / low).rolling(12).mean() / np.log(high / low).shift(12).rolling(288, min_periods=100).mean(),
         "rk_x12": r[12].rank(axis=1, pct=True), "rk_x48": r[48].rank(axis=1, pct=True),
         "rk_taker12": tr.rolling(12).mean().rank(axis=1, pct=True)}
    G = pd.DataFrame({"m1": mkt[1], "m12": mkt[12], "m48": mkt[48], "m288": mkt[288],
                      "hod": (np.asarray(close.index) // 3600) % 24}, index=close.index)
    return F, G


def frame(close, high, low, F, G):
    idx = close.index
    ts = idx[(np.asarray(idx) % (STEP * M5)) == 0]
    X = pd.concat({k: v.loc[ts].stack(future_stack=True) for k, v in F.items()}, axis=1)
    X.index.names = ["t", "sym"]
    X = X.join(G.loc[ts], on="t")
    lc = np.log(close)
    y = (lc.shift(-HZN) - lc)
    X["y"] = y.loc[ts].stack(future_stack=True).reindex(X.index).values
    X["y"] = X["y"] - X.groupby(level="t")["y"].transform("mean")
    # ejecución maker: mínimo/máximo de las próximas FILL_BARS velas
    fut_low = pd.concat([low.shift(-k) for k in range(1, FILL_BARS + 1)]).groupby(level=0).min()
    fut_high = pd.concat([high.shift(-k) for k in range(1, FILL_BARS + 1)]).groupby(level=0).max()
    X["c0"] = close.loc[ts].stack(future_stack=True).reindex(X.index).values
    X["lo"] = fut_low.loc[ts].stack(future_stack=True).reindex(X.index).values
    X["hi"] = fut_high.loc[ts].stack(future_stack=True).reindex(X.index).values
    X["exit"] = close.shift(-HZN).loc[ts].stack(future_stack=True).reindex(X.index).values
    return X.dropna(subset=["y", "c0", "exit"])


def walk(X, start, end):
    feats = [c for c in X.columns if c not in ("y", "c0", "lo", "hi", "exit")]
    t = X.index.get_level_values("t")
    preds = []
    for b0 in range(start, end + 1, 30 * D):
        tr = X[t + HZN * M5 <= b0]
        te = X[(t >= b0) & (t < b0 + 30 * D)]
        if te.empty:
            continue
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=500,
                                          l2_regularization=1.0, random_state=0).fit(tr[feats], tr["y"])
        preds.append(pd.Series(m.predict(te[feats]), index=te.index))
    return pd.concat(preds)


def simulate(X, pred, maker=True, n=3):
    d = X.loc[pred.index].assign(p=pred)
    rows = []
    for t, g in d.groupby(level="t"):
        g = g.droplevel("t")
        if len(g) < 15:
            continue
        legs = [(s, +1) for s in g["p"].nlargest(n).index] + [(s, -1) for s in g["p"].nsmallest(n).index]
        pnl, filled = 0.0, 0
        for s, side in legs:
            r = g.loc[s]
            if maker:
                lim = r["c0"] * (1 - OFF * side)
                hit = (r["lo"] < lim) if side > 0 else (r["hi"] > lim)
                if not hit:
                    continue
                entry, fee = lim, FEE_MAKER + FEE_TAKER
            else:
                entry, fee = r["c0"], 2 * FEE_TAKER
            pnl += (side * math.log(r["exit"] / entry) - fee) / (2 * n)
            filled += 1
        rows.append({"t": t, "net": pnl, "fill": filled / (2 * n)})
    return pd.DataFrame(rows)


def stat(pf, a, b):
    s = pf[(pf["t"] >= a) & (pf["t"] < b)]
    day = s.groupby(s["t"] // D)["net"].sum()
    t = day.mean() / (day.std() / math.sqrt(len(day))) if len(day) > 2 else np.nan
    return day.mean() * 365 * 100, t, s["fill"].mean()


def main(data="/home/claude/data2/m5"):
    close, high, low, qv, tb, n = load(data)
    F, G = features(close, high, low, qv, tb, n)
    X = frame(close, high, low, F, G)
    t0, t1 = int(close.index.min()), int(close.index.max())
    a_val = t0 + int((t1 - t0) * 0.5)
    a_hold = t0 + int((t1 - t0) * (8 / 12))
    print(f"N5 | filas: {len(X):,} | val desde {pd.to_datetime(a_val, unit='s'):%Y-%m-%d}, holdout desde {pd.to_datetime(a_hold, unit='s'):%Y-%m-%d}")
    pred = walk(X, a_val, t1)
    ic = pd.DataFrame({"p": pred, "y": X.loc[pred.index, "y"]}).groupby(level="t").apply(lambda g: g["p"].corr(g["y"], method="spearman"))
    for lbl, maker in (("maker (límite 2pb, 15 min)", True), ("taker (a mercado)", False)):
        pf = simulate(X, pred, maker)
        v = stat(pf, a_val, a_hold)
        h = stat(pf, a_hold, t1 + 1)
        print(f"  {lbl:28s} val {v[0]:7.1f}%/año t={v[1]:5.2f} | holdout {h[0]:7.1f}%/año t={h[1]:5.2f} | llenado {h[2]:.0%}")
    for lbl, (a, b) in (("val", (a_val, a_hold)), ("hold", (a_hold, t1 + 1))):
        s = ic[(ic.index >= a) & (ic.index < b)].dropna()
        print(f"  IC {lbl}: {s.mean():+.4f} (t={s.mean()/(s.std()/math.sqrt(len(s))):.2f})")


if __name__ == "__main__":
    main(*(sys.argv[1:]))

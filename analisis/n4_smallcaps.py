"""N4: monedas fuera del top 20 (Binance spot, velas 4h).

Universo dinámico: puestos 21-150 por volumen de los últimos 30 días (sin stables
ni tokens apalancados). Menos bots compitiendo, pero más costo.
  a) barrido de variables sueltas (IC por corte transversal, corrección BH)
  b) modelo combinado walk-forward (reentreno cada 30 días), long 5 mejores / short 5 peores
Costo 0.10% por lado sobre lo rotado (sin funding: dato no disponible para todas).
Vale la pena si en holdout neto >= 20%/año con t >= 2 y positivo en validación.
"""
import math
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from panel import bh, pval

B = 4 * 3600
D = 86400
FEE = 0.001
TOP20 = {"BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "AVAX", "LINK", "SUI", "LTC", "DOT", "NEAR", "APT", "ARB", "OP",
         "INJ", "TIA", "WIF", "PEPE"}


def load(data):
    c = pd.read_csv(f"{data}/binance_4h.csv.gz")
    c = c[~c["sym"].str.contains(r"(UP|DOWN|BULL|BEAR)USDT$")]
    base = c["sym"].str.replace("USDT$", "", regex=True)
    stable = base.isin(["USDC", "FDUSD", "TUSD", "USDP", "DAI", "EUR", "AEUR", "USDE", "BUSD", "XUSD", "USD1", "PAXG", "WBTC", "WBETH", "BFUSD"])
    c = c[~stable & ~base.isin(TOP20)]
    piv = lambda col: c.pivot_table(index="close_ts", columns="sym", values=col)  # noqa: E731
    close, high, low, qv, tb = piv("close"), piv("high"), piv("low"), piv("quote_volume"), piv("taker_buy_quote")
    idx = pd.RangeIndex(int(close.index.min()), int(close.index.max()) + B, B)
    return [x.reindex(idx) for x in (close, high, low, qv, tb)]


def build(data):
    close, high, low, qv, tb = load(data)
    lc = np.log(close)
    vol30 = qv.rolling(180, min_periods=120).sum()
    rank = vol30.rank(axis=1, ascending=False)
    member = (rank <= 130) & lc.notna()  # puestos 21-150 del total (top 20 ya excluido)
    r = {k: lc - lc.shift(k) for k in (1, 6, 42, 180)}
    mkt = {k: v.where(member).mean(axis=1) for k, v in r.items()}
    lqv = np.log(qv.replace(0, np.nan))
    F = {
        "r1": r[1], "r6": r[6], "r42": r[42], "r180": r[180],
        "exc6": r[6].sub(mkt[6], axis=0), "exc42": r[42].sub(mkt[42], axis=0),
        "volz": lqv - lqv.shift(1).rolling(42, min_periods=20).mean(),
        "rng": np.log(high / low) / np.log(high / low).shift(1).rolling(42, min_periods=20).mean(),
        "taker": (tb / qv) - (tb / qv).shift(1).rolling(42, min_periods=20).mean(),
        "size": np.log(vol30),
        "rk_r6": r[6].where(member).rank(axis=1, pct=True), "rk_r42": r[42].where(member).rank(axis=1, pct=True),
        "rk_volz": (lqv - lqv.shift(1).rolling(42, min_periods=20).mean()).where(member).rank(axis=1, pct=True),
    }
    G = pd.DataFrame({"mkt_r1": mkt[1], "mkt_r6": mkt[6], "mkt_r42": mkt[42],
                      "hod": ((np.asarray(close.index) // 3600) % 24)}, index=close.index)
    fwd = {h: lc.shift(-h) - lc for h in (1, 6)}
    return close.index, member, F, G, fwd


def frame(idx, member, F, G, fwd, h, step):
    ts = idx[(np.asarray(idx) % (step * B)) == 0]
    m = member.loc[ts].stack()
    m = m[m]
    X = pd.concat({k: v.loc[ts].stack(future_stack=True) for k, v in F.items()}, axis=1).reindex(m.index)
    X.index.names = ["t", "sym"]
    X = X.join(G.loc[ts], on="t")
    raw = fwd[h].loc[ts].stack(future_stack=True).reindex(m.index)
    X["raw"] = raw.values
    X["y"] = X["raw"] - X.groupby(level="t")["raw"].transform("mean")
    return X.dropna(subset=["raw"])


def walk(X, h, start, end, cap=400_000):
    feats = [c for c in X.columns if c not in ("y", "raw")]
    t = X.index.get_level_values("t")
    preds = []
    for b0 in range(start, end + 1, 30 * D):
        tr = X[(t + h * B <= b0)].tail(cap)
        te = X[(t >= b0) & (t < b0 + 30 * D)]
        if te.empty or len(tr) < 20_000:
            continue
        mdl = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=300,
                                            l2_regularization=1.0, random_state=0).fit(tr[feats], tr["y"])
        preds.append(pd.Series(mdl.predict(te[feats]), index=te.index))
    return pd.concat(preds)


def portfolio(X, pred, n=5):
    d = X.loc[pred.index, ["raw"]].assign(p=pred)
    rows, wp = [], pd.Series(dtype=float)
    for t, g in d.groupby(level="t"):
        g = g.droplevel("t")
        if len(g) < 30:
            continue
        w = pd.Series(0.0, index=g.index)
        w[g["p"].nlargest(n).index] = 0.5 / n
        w[g["p"].nsmallest(n).index] = -0.5 / n
        u = w.index.union(wp.index)
        turn = (w.reindex(u, fill_value=0) - wp.reindex(u, fill_value=0)).abs().sum()
        gross = (w * g["raw"]).sum()
        rows.append({"t": t, "gross": gross, "net": gross - FEE * turn})
        wp = w
    return pd.DataFrame(rows)


def ann(pf, a, b, step):
    s = pf[(pf["t"] >= a) & (pf["t"] <= b)]
    if s.empty:
        return np.nan, np.nan, np.nan
    per = 365 * 6 / step
    day = s.groupby(s["t"] // D)["net"].mean()
    t = day.mean() / (day.std() / math.sqrt(len(day)))
    return s["gross"].mean() * per * 100, s["net"].mean() * per * 100, t


def main(data="/home/claude/data2/wide"):
    idx, member, F, G, fwd = build(data)
    tq = np.asarray(idx, float)
    valid = member.sum(axis=1) >= 60
    v_idx = tq[valid.values]
    q1, q2 = np.quantile(v_idx, 0.5), np.quantile(v_idx, 0.7)
    print(f"N4 | barras 4h: {len(idx)} | monedas medias en universo: {member.sum(axis=1)[valid].mean():.0f}")
    print(f"  train hasta {pd.to_datetime(q1, unit='s'):%Y-%m-%d}, val hasta {pd.to_datetime(q2, unit='s'):%Y-%m-%d}")
    # a) barrido de variables sueltas (IC de Spearman por barra, horizonte 6 barras)
    X6 = frame(idx, member, F, G, fwd, 6, 6)
    feats = [c for c in X6.columns if c not in ("y", "raw", "hod")]
    rows = []
    tt = X6.index.get_level_values("t")
    for f in feats:
        ic = X6.groupby(level="t").apply(lambda g: g[f].corr(g["y"], method="spearman")).dropna()
        for part, m in (("train", ic.index <= q1), ("val", (ic.index > q1) & (ic.index <= q2)), ("hold", ic.index > q2)):
            s = ic[m]
            rows.append({"var": f, "part": part, "ic": s.mean() if len(s) else np.nan, "t": s.mean() / (s.std() / math.sqrt(len(s))) if len(s) > 2 and s.std() > 0 else np.nan})
    ic = pd.DataFrame(rows).pivot(index="var", columns="part", values=["ic", "t"])
    ic.columns = [f"{a}_{b}" for a, b in ic.columns]
    ic["p"] = ic["t_train"].fillna(0).map(pval)
    ic["bh"] = bh(ic["p"].values)
    print(ic[["ic_train", "t_train", "bh", "ic_val", "t_val", "ic_hold", "t_hold"]].round(3).sort_values("t_train").to_string())
    # b) modelo combinado
    for h, step in ((6, 6), (1, 1)):
        X = X6 if h == 6 else frame(idx, member, F, G, fwd, 1, 1)
        pred = walk(X, h, int(q1), int(tq.max()))
        pf = portfolio(X, pred)
        for part, (a, b) in (("val", (q1, q2)), ("hold", (q2, tq.max()))):
            g_, n_, t_ = ann(pf, a, b, step)
            print(f"  modelo h={h*4}h {part}: bruto {g_:7.1f}%/año | neto {n_:7.1f}%/año t={t_:5.2f}")


if __name__ == "__main__":
    main(*(sys.argv[1:]))

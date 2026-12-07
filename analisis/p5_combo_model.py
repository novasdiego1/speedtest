"""P5: modelo que combina señales débiles (sin hipótesis previa sobre cuál sirve).

~20 variables por moneda y hora: retornos pasados, volumen y rango relativos,
funding, rankings entre monedas, mercado, BTC, temperatura de Polymarket, hora/día.
Objetivo: retorno en exceso vs canasta en las siguientes h horas.
Walk-forward: se reentrena cada 30 días SOLO con datos cuyo resultado ya se conocía.
Portafolio: long las 3 con mejor predicción, short las 3 peores (neutral al mercado).
Incluye funding pagado/cobrado y comisión 0.05% por lado sobre lo rotado.
Hiperparámetros fijados de antemano, sin ajuste.
"""
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from panel import D, H, build, split_ranges, tstat_by_day

FEE_SIDE = 0.0005
NLEG = 3


def features(P):
    lc = np.log(P["close"])
    r = {k: lc - lc.shift(k) for k in (1, 4, 24, 168)}
    fund = P["fund"]
    f24 = fund.rolling(24, min_periods=20).sum()
    fz = (f24 - f24.shift(1).rolling(720, min_periods=300).mean()) / f24.shift(1).rolling(720, min_periods=300).std()
    mkt = {k: v.mean(axis=1) for k, v in r.items()}
    F = {
        "r1": r[1], "r4": r[4], "r24": r[24], "r168": r[168],
        "volz": P["volz"], "volz24": P["volz"].rolling(24, min_periods=12).mean(), "rz": P["rz"],
        "fund": fund, "fund24": f24, "fundz": fz,
        "rk_r24": r[24].rank(axis=1, pct=True), "rk_r168": r[168].rank(axis=1, pct=True),
        "rk_fund24": f24.rank(axis=1, pct=True), "rk_volz": P["volz"].rank(axis=1, pct=True),
        "exc_r24": r[24].sub(mkt[24], axis=0),
    }
    idx = P["idx"]
    glob = pd.DataFrame({
        "mkt_r1": mkt[1], "mkt_r24": mkt[24], "mkt_r168": mkt[168], "btc_r24": r[24]["BTC"],
        "pm_temp_z": P["pm"]["temp_z"].reindex(idx), "pm_jump_rate": P["pm"]["jump_rate"].reindex(idx),
        "hod_s": np.sin(2 * np.pi * ((np.asarray(idx) // H) % 24) / 24),
        "hod_c": np.cos(2 * np.pi * ((np.asarray(idx) // H) % 24) / 24),
        "dow": ((np.asarray(idx) // D) + 3) % 7,
    }, index=idx)
    return F, glob


def long_frame(P, F, glob, h, step_h):
    idx = pd.Index(P["idx"])
    ts = idx[(idx % (step_h * H)) == 0]
    parts = []
    for name, df in F.items():
        parts.append(df.loc[ts].stack(future_stack=True).rename(name))
    X = pd.concat(parts, axis=1)
    X.index.names = ["t", "sym"]
    g = glob.loc[ts]
    X = X.join(g, on="t")
    fsum = P["fund"].rolling(h, min_periods=1).sum().shift(-h)
    X["y"] = P["exc"][h].loc[ts].stack(future_stack=True)
    X["raw"] = P["fwd"][h].loc[ts].stack(future_stack=True)
    X["fsum"] = fsum.loc[ts].stack(future_stack=True)
    return X.dropna(subset=["raw"])


def walk_forward(X, h, model_name, start, end):
    feats = [c for c in X.columns if c not in ("y", "raw", "fsum")]
    t_all = X.index.get_level_values("t")
    preds = []
    block = 30 * D
    for b0 in range(start, end + 1, block):
        b1 = min(b0 + block, end + 1)
        tr = X[(t_all + h * H <= b0) & X["y"].notna()]
        te = X[(t_all >= b0) & (t_all < b1)]
        if te.empty or len(tr) < 5000:
            continue
        if model_name == "gbm":
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3,
                                              min_samples_leaf=200, l2_regularization=1.0, random_state=0)
            m.fit(tr[feats], tr["y"])
            p = m.predict(te[feats])
        else:
            mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1)
            m = Ridge(alpha=10.0).fit(((tr[feats] - mu) / sd).fillna(0), tr["y"])
            p = m.predict(((te[feats] - mu) / sd).fillna(0))
        preds.append(pd.Series(p, index=te.index))
    return pd.concat(preds) if preds else pd.Series(dtype=float)


def portfolio(X, pred):
    d = X.loc[pred.index, ["raw", "fsum"]].assign(pred=pred)
    rows, w_prev = [], pd.Series(dtype=float)
    for t, g in d.groupby(level="t"):
        g = g.droplevel("t").dropna(subset=["pred", "raw"])
        if len(g) < 10:
            continue
        w = pd.Series(0.0, index=g.index)
        w[g["pred"].nlargest(NLEG).index] = 0.5 / NLEG
        w[g["pred"].nsmallest(NLEG).index] = -0.5 / NLEG
        allc = w.index.union(w_prev.index)
        turn = (w.reindex(allc, fill_value=0) - w_prev.reindex(allc, fill_value=0)).abs().sum()
        gross = (w * g["raw"]).sum() - (w * g["fsum"].fillna(0)).sum()
        rows.append({"t": t, "gross": gross, "net": gross - FEE_SIDE * turn, "turn": turn})
        w_prev = w
    return pd.DataFrame(rows)


def summarize(pf, step_h, label):
    per_year = 365 * 24 / step_h
    out = {}
    for col in ("gross", "net"):
        m, t, k = tstat_by_day(pf[col].values, pf["t"].values)
        sd = pf[col].std()
        out[col] = (m * per_year * 100, m / sd * math.sqrt(per_year) if sd > 0 else np.nan, t)
    print(f"  {label:28s} bruto {out['gross'][0]:7.1f}%/año (Sharpe {out['gross'][1]:5.2f}, t={out['gross'][2]:5.2f}) | "
          f"neto {out['net'][0]:7.1f}%/año (Sharpe {out['net'][1]:5.2f}, t={out['net'][2]:5.2f}) | rotación media {pf['turn'].mean():.2f}")
    return out


def main():
    P = build()
    F, glob = features(P)
    rng = split_ranges(P)
    results = {}
    for h, step in ((4, 4), (24, 24)):
        X = long_frame(P, F, glob, h, step)
        print(f"\nP5 | horizonte {h}h, rebalanceo cada {step}h | filas: {len(X):,}")
        for mname in ("gbm", "ridge"):
            pred = walk_forward(X, h, mname, rng["val"][0], rng["hold"][1])
            pf = portfolio(X, pred)
            ic = pd.DataFrame({"p": pred, "y": X.loc[pred.index, "y"]}).dropna()
            ic_t = ic.groupby(level="t").apply(lambda g: g["p"].corr(g["y"], method="spearman")).dropna()
            for part in ("val", "hold"):
                a, b = rng[part]
                sub = pf[(pf["t"] >= a) & (pf["t"] <= b)]
                ics = ic_t[(ic_t.index >= a) & (ic_t.index <= b)]
                print(f"  [{mname} {part}] IC medio {ics.mean():+.4f} (t={ics.mean()/(ics.std()/math.sqrt(len(ics))):.2f})")
                results[(h, mname, part)] = summarize(sub, step, f"{mname} {h}h {part}")
    print("\nCriterio: vale la pena si en holdout neto >= 20%/año con t >= 2 (y también positivo en validación).")
    for (h, mname, part), r in results.items():
        if part == "hold" and r["net"][0] >= 20 and r["net"][2] >= 2 and results[(h, mname, "val")]["net"][0] > 0:
            print(f"P5 VALE LA PENA: {mname} {h}h")


if __name__ == "__main__":
    main()

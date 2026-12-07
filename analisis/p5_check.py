"""Pruebas de robustez del modelo P5 (gbm 4h).

1. Entrar 1h tarde (si la ventaja muere, depende de ejecución instantánea).
2. Comisiones más altas.
3. Más/menos monedas por lado.
4. Mes a mes en holdout.
5. Quitar grupos de variables para ver de dónde sale la ventaja.
"""
import math

import numpy as np
import pandas as pd

import p5_combo_model as M
from panel import D, H, build, split_ranges, tstat_by_day


def delayed(P, h, lag=1):
    lc = np.log(P["close"])
    raw = lc.shift(-(h + lag)) - lc.shift(-lag)
    fsum = P["fund"].rolling(h, min_periods=1).sum().shift(-(h + lag))
    return raw, fsum


def run(X, pred, fee=M.FEE_SIDE, nleg=3):
    M.FEE_SIDE, M.NLEG = fee, nleg
    pf = M.portfolio(X, pred)
    M.FEE_SIDE, M.NLEG = 0.0005, 3
    return pf


def stat(pf, a, b, col="net", step=4):
    s = pf[(pf["t"] >= a) & (pf["t"] <= b)]
    m, t, k = tstat_by_day(s[col].values, s["t"].values)
    return m * 365 * 24 / step * 100, t


def main():
    P = build()
    F, glob = M.features(P)
    rng = split_ranges(P)
    h = 4
    X = M.long_frame(P, F, glob, h, 4)
    pred = M.walk_forward(X, h, "gbm", rng["val"][0], rng["hold"][1])
    base = run(X, pred)
    va, ho = rng["val"], rng["hold"]
    def line(lbl, pf):
        v, vt = stat(pf, *va)
        o, ot = stat(pf, *ho)
        print(f"{lbl:34s} val {v:7.1f}%/año t={vt:5.2f} | holdout {o:7.1f}%/año t={ot:5.2f}")
    line("base (neto, 0.05%/lado)", base)
    # 1. entrada 1h tarde
    raw_d, fs_d = delayed(P, h, 1)
    ts = X.index.get_level_values("t").unique()
    Xd = X.copy()
    Xd["raw"] = raw_d.loc[ts].stack(future_stack=True).reindex(X.index).values
    Xd["fsum"] = fs_d.loc[ts].stack(future_stack=True).reindex(X.index).values
    line("entrada 1h tarde", run(Xd, pred))
    raw_d2, fs_d2 = delayed(P, h, 2)
    Xd2 = X.copy()
    Xd2["raw"] = raw_d2.loc[ts].stack(future_stack=True).reindex(X.index).values
    Xd2["fsum"] = fs_d2.loc[ts].stack(future_stack=True).reindex(X.index).values
    line("entrada 2h tarde", run(Xd2, pred))
    # 2. comisiones
    line("comisión 0.075%/lado", run(X, pred, fee=0.00075))
    line("comisión 0.10%/lado", run(X, pred, fee=0.001))
    # 3. patas
    line("2 monedas por lado", run(X, pred, nleg=2))
    line("5 monedas por lado", run(X, pred, nleg=5))
    # 4. mes a mes en holdout
    hb = base[(base["t"] >= ho[0]) & (base["t"] <= ho[1])].copy()
    hb["mes"] = pd.to_datetime(hb["t"], unit="s").dt.to_period("M")
    mm = hb.groupby("mes")["net"].sum() * 100
    print("holdout mes a mes (neto %):", " ".join(f"{p.strftime('%y-%m')}:{v:+.1f}" for p, v in mm.items()),
          f"| meses positivos {int((mm > 0).sum())}/{len(mm)}")
    vb = base[(base["t"] >= va[0]) & (base["t"] <= va[1])].copy()
    vb["mes"] = pd.to_datetime(vb["t"], unit="s").dt.to_period("M")
    mv = vb.groupby("mes")["net"].sum() * 100
    print("validación mes a mes (neto %):", " ".join(f"{p.strftime('%y-%m')}:{v:+.1f}" for p, v in mv.items()))
    # 5. ablación
    groups = {
        "sin retornos cortos (r1,r4)": ["r1", "r4", "mkt_r1"],
        "sin funding": ["fund", "fund24", "fundz", "rk_fund24"],
        "sin Polymarket": ["pm_temp_z", "pm_jump_rate"],
        "sin volumen/rango": ["volz", "volz24", "rz", "rk_volz"],
        "sin hora/día": ["hod_s", "hod_c", "dow"],
        "sin retornos largos": ["r24", "r168", "rk_r24", "rk_r168", "exc_r24", "mkt_r24", "mkt_r168", "btc_r24"],
    }
    for lbl, cols in groups.items():
        p2 = M.walk_forward(X.drop(columns=cols), h, "gbm", va[0], ho[1])
        line(lbl, run(X, p2))


if __name__ == "__main__":
    main()

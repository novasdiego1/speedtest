"""P1: minería de secuencias de estados, sin hipótesis previa.

Cada hora, cada moneda se codifica en un estado de 27 combinaciones:
  retorno de la hora (tercil), volumen relativo (tercil), rango relativo (tercil).
Los terciles se calculan con los últimos 30 días (sin mirar el futuro).
Patrón = estado de la hora anterior + estado actual (729 patrones).
Objetivo: retorno en exceso vs la canasta en las siguientes 1h, 4h y 24h.
"""
import numpy as np
import pandas as pd

from panel import H, bh, build, pval, tstat_by_day

COST = 0.002  # moneda + cobertura con la canasta, ida y vuelta


def terciles(df, w=720):
    lo = df.shift(1).rolling(w, min_periods=300).quantile(1 / 3)
    hi = df.shift(1).rolling(w, min_periods=300).quantile(2 / 3)
    out = pd.DataFrame(np.where(df < lo, 0, np.where(df > hi, 2, 1)), index=df.index, columns=df.columns).astype(float)
    return out.where(lo.notna() & df.notna())


def main():
    P = build()
    a, b, c = terciles(P["r1"]), terciles(P["volz"]), terciles(P["rz"])
    state = a * 9 + b * 3 + c
    pat = state.shift(1) * 27 + state
    long = pat.stack().rename("pat").reset_index()
    long.columns = ["t", "sym", "pat"]
    for h in (1, 4, 24):
        long[f"x{h}"] = P["exc"][h].stack().reindex(pd.MultiIndex.from_frame(long[["t", "sym"]])).values
    long["split"] = P["split"].reindex(long["t"]).values
    long = long.dropna(subset=["pat"])
    long["pat"] = long["pat"].astype(int)
    print(f"P1 | observaciones: {len(long):,}")

    tr = long[long["split"] == "train"]
    rows = []
    grp = {p: g for p, g in tr.groupby("pat")}
    for p in range(729):
        g = grp.get(p)
        if g is None or len(g) < 150:
            continue
        for h in (1, 4, 24):
            m, t, k = tstat_by_day(g[f"x{h}"], g["t"])
            rows.append({"pat": p, "h": h, "n": len(g), "k": k, "mean_bps": m * 1e4, "t": t, "p": pval(t)})
    res = pd.DataFrame(rows)
    res["bh"] = bh(res["p"].fillna(1).values)
    print(f"pruebas en entrenamiento: {len(res)} | p<0.05 crudo: {(res.p<0.05).sum()} (esperado por azar ~{0.05*len(res):.0f}) | sobreviven BH 5%: {res["bh"].sum()}")
    surv = res[res["bh"]].copy()
    out = []
    for r in surv.itertuples():
        sgn = np.sign(r.mean_bps)
        rec = {"pat": r.pat, "h": r.h, "train_bps": r.mean_bps, "train_t": r.t}
        for part in ("val", "hold"):
            g = long[(long["split"] == part) & (long["pat"] == r.pat)]
            m, t, k = tstat_by_day(sgn * g[f"x{r.h}"], g["t"])
            mn, tn, _ = tstat_by_day(sgn * g[f"x{r.h}"] - COST, g["t"])
            rec.update({f"{part}_bps": m * 1e4, f"{part}_t": t, f"{part}_neto_bps": mn * 1e4, f"{part}_neto_t": tn, f"{part}_k": k})
        out.append(rec)
    out = pd.DataFrame(out)
    if out.empty:
        print("P1: ningún patrón sobrevive la corrección en entrenamiento.")
        return
    val_ok = out[(out["val_t"] >= 2)]
    print(f"pasan validación (mismo signo, t>=2): {len(val_ok)}")
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(out.sort_values("train_t", key=abs, ascending=False).head(20).round(2).to_string(index=False))
    hold_ok = val_ok[(val_ok["hold_t"] >= 2) & (val_ok["hold_neto_bps"] >= 20) & (val_ok["hold_neto_t"] >= 2)]
    print(f"P1 VALE LA PENA: {len(hold_ok)} patrón(es)" if len(hold_ok) else
          "P1: ninguno pasa holdout con >= 0.20% neto por operación.")
    if len(hold_ok):
        print(hold_ok.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

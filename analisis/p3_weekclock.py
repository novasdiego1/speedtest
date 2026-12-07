"""P3: huella horaria semanal.

¿Hay horas de la semana (168) en que la canasta de 20 criptos, o BTC solo,
sube/baja de forma sistemática? Se prueba cada hora de la semana y luego se
juntan las horas sobrevivientes contiguas en un bloque operable (1 operación por bloque).
Costo 0.10% ida y vuelta por bloque.
"""
import numpy as np
import pandas as pd

from panel import H, bh, build, pval, tstat_by_day

COST = 0.001


def main():
    P = build()
    idx = pd.Index(P["idx"])
    how = ((idx // H) + 72) % 168  # 1970-01-01 fue jueves -> 0 = lunes 00 UTC
    series = {"canasta": P["mkt_fwd"][1], "BTC": P["fwd"][1]["BTC"]}
    sp = P["split"]
    rows = []
    for name, s in series.items():
        for hw in range(168):
            m = (how == hw) & (sp == "train").values
            mean, t, k = tstat_by_day(s[m].values, s[m].index.values)
            rows.append({"serie": name, "hw": hw, "train_bps": mean * 1e4, "train_t": t, "p": pval(t)})
    res = pd.DataFrame(rows)
    res["bh"] = bh(res["p"].fillna(1).values)
    print(f"P3 | pruebas: {len(res)} | p<0.05 crudo: {(res.p<0.05).sum()} (azar ~{0.05*len(res):.0f}) | sobreviven BH: {res.bh.sum()}")
    surv = res[res["bh"]]
    if surv.empty:
        print("P3: ninguna hora de la semana sobrevive la corrección.")
        return
    for name, g in surv.groupby("serie"):
        s = series[name]
        for r in g.itertuples():
            sgn = np.sign(r.train_bps)
            rec = f"{name} {['Lun','Mar','Mié','Jue','Vie','Sáb','Dom'][r.hw//24]} {r.hw%24:02d}h UTC | train {r.train_bps:+.1f}bps t={r.train_t:.2f}"
            for part in ("val", "hold"):
                m = (how == r.hw) & (sp == part).values
                mean, t, k = tstat_by_day(sgn * s[m].values, s[m].index.values)
                mn, tn, _ = tstat_by_day(sgn * s[m].values - COST, s[m].index.values)
                rec += f" | {part} {mean*1e4:+.1f}bps t={t:.2f} neto {mn*1e4:+.1f}bps"
            print(rec)


if __name__ == "__main__":
    main()

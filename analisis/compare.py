import pandas as pd, sys
s = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "../mm/snap.csv").sort_values("ts")
restart = pd.Timestamp("2026-12-10 14:55", tz="UTC").timestamp(); tend = s.ts.max(); t24 = tend-86400
live = set(s[s.ts>=restart].cid)              # mercados que operaron después del reinicio
s = s[s.cid.isin(live)]
def tot(t, var):
    x = s[(s.ts<=t)&(s.variante==var)].groupby("cid")[["recompensa","mtm"]].last().sum()
    return x if len(x) else pd.Series({"recompensa":0.0,"mtm":0.0})
print(f"desde reinicio {(tend-restart)/3600:.1f} h | mercados vivos: {len(live)}")
for var in ("cerca","lejos","freno"):
    b0 = tot(restart, var); ts=[t for t in sorted(s.ts.unique()) if t>=restart][::8]
    path = [(tot(t,var)-b0) for t in ts]; net=[p.recompensa+p.mtm for p in path]
    e = tot(tend,var)-b0; d = tot(tend,var)-tot(t24,var)
    print(f"{var:6s} rec ${e.recompensa:6.2f} pos ${e.mtm:+7.2f} neto ${e.recompensa+e.mtm:+7.2f} | peor {min(net):+.0f} mejor {max(net):+.0f} | 24h: rec ${d.recompensa:.2f} pos ${d.mtm:+.2f}")

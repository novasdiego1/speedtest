import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude")
import polymarket_btc_study as S

# --- clasificador
qs = ["Will the Fed decrease interest rates by 25 bps after the December 2025 meeting?",
      "Fed increases interest rates by 25+ bps after March meeting?",
      "No change in Fed interest rates after June meeting?",
      "US recession in 2025?",
      "Will Trump lower tariffs on China by May 31?",
      "Will Trump impose new tariffs on the EU?",
      "Will the government shutdown end by October 15?",
      "Will the SEC approve a Solana ETF in 2025?",
      "Will Bitcoin reach $150,000 in December?",
      "Bitcoin above 100k on Friday?",
      "Will Trump create a strategic bitcoin reserve?"]
for q in qs: print(S.classify(q), "|", q)

# --- datos sintéticos
rng = np.random.default_rng(1)
H = S.HOUR; T0 = 1_704_067_200; N = 24*400
ts = T0 + H*np.arange(1, N+1)

def make(scenario):
    r = rng.normal(0, 0.006, N)          # ruido BTC ~0.6%/h
    shocks_t = sorted(rng.choice(np.arange(48, N-48), 120, replace=False))
    D = rng.choice([-1, 1], len(shocks_t))
    for t, d in zip(shocks_t, D):
        if scenario == "forward":  r[t+1:t+5] += d*0.0015   # BTC sigue al shock (+0.6% en 4h)
        if scenario == "lag":      r[t-3:t+1] += d*0.0015   # BTC se movió antes
    btc = pd.DataFrame({"close_ts": ts, "close": 50000*np.exp(np.cumsum(r))})
    # construir shocks como si vinieran de detect_shocks (mercado sign=+1)
    sh = pd.DataFrame({"t": ts[shocks_t], "dp": 0.1*D, "direction": D, "token": "x", "category": "fed_recorte"})
    return btc, sh

for sc in ["forward", "none", "lag"]:
    btc, sh = make(sc)
    ev = S.add_btc_returns(S.aggregate_by_hour(sh), btc)
    summ = S.summarize(ev, btc)
    print(f"\n=== escenario {sc} ===")
    print(summ[["ventana","n","media_bps","t","train_t","test_t","neto_media_bps"]].round(2).to_string(index=False))
    print(S.verdict(summ))

# --- serie de probabilidad + detect_shocks
pts = [{"t": T0 + 600 + i*H, "p": 0.40} for i in range(30)] + [{"t": T0 + 600 + 30*H, "p": 0.55}] + \
      [{"t": T0 + 600 + i*H, "p": 0.55} for i in range(31, 60)] + [{"t": T0 + 600 + 60*H, "p": 0.99}]
s = S.build_prob_series(pts)
print("\nshocks detectados:", S.detect_shocks(s, end_ts=T0+600+61*H, sign=-1))

Two-clock crash times, theta = 15 (PR < theta):

| lambda | t*(J-I) | t*(M) | t*(W_U) | t_grok | s* = etalambda t*(J-I) | s_grok | t_grok/t*(J-I) |
|---|---|---|---|---|---|---|---|
| 0.25 | 1442 | 1442 | 18906 | 18906 | 0.36 | 4.73 | 13 |
| 0.5 | 1442 | 1442 | 11739 | 10672 | 0.72 | 5.34 | 7.40 |
| 1 | 1919 | 1745 | 5476 | 5476 | 1.92 | 5.48 | 2.85 |
| 2 | 2323 | 1586 | 2810 | 2323 | 4.65 | 4.65 | 1.00 |
| 4 | 985 | 814 | 1192 | 985 | 3.94 | 3.94 | 1.00 |

log10 t* vs log10 lambda slopes (the clock each crash rides):
  raw      t*(J-I)  : -0.04 +/- 0.17  (fast clock, expected ~0)
  centered t*(C M_p): -1.17 +/- 0.05  (etalambda t clock, expected ~-1)
  centered t*(C D_p): -1.10 +/- 0.04  (etalambda t clock, expected ~-1)
           t*(W_U)  : -1.00 +/- 0.05  (etalambda t clock, expected ~-1)
           t_grok   : -1.07 +/- 0.05  (etalambda t clock, expected ~-1)
Two clocks: the RAW PR crash is weakly lambda-dependent (~0); every centered / weight-space crash rides the etalambda t clock (~-1) with t_grok.

Threshold sensitivity (theta in [10, 15, 20]): theta=10: slope(t*_JmI)=-0.15, slope(t_grok)=-1.07 | theta=15: slope(t*_JmI)=-0.04, slope(t_grok)=-1.07 | theta=20: slope(t*_JmI)=-0.08, slope(t_grok)=-1.07

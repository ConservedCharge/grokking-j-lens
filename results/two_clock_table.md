Two-clock crash times, theta = 15 (PR < theta):

| lambda | t*(J-I) | t*(M) | t*(W_U) | t_grok | s* = etalambda t*(J-I) | s_grok | t_grok/t*(J-I) |
|---|---|---|---|---|---|---|---|
| 0.25 | 1368 | 1368 | 18157 | 19065 | 0.34 | 4.77 | 14 |
| 0.5 | 1436 | 1436 | 11147 | 10111 | 0.72 | 5.06 | 7.04 |
| 1 | 1833 | 1746 | 5107 | 5107 | 1.83 | 5.11 | 2.79 |
| 2 | 2339 | 1583 | 2844 | 2339 | 4.68 | 4.68 | 1.00 |
| 4 | 972 | 762 | 1125 | 972 | 3.89 | 3.89 | 1.00 |

log10 t* vs log10 lambda slopes (the clock each crash rides):
  raw      t*(J-I)  : -0.03 +/- 0.17  (fast clock, expected ~0)
  centered t*(C M_p): -1.15 +/- 0.05  (etalambda t clock, expected ~-1)
  centered t*(C D_p): -1.13 +/- 0.04  (etalambda t clock, expected ~-1)
           t*(W_U)  : -1.00 +/- 0.06  (etalambda t clock, expected ~-1)
           t_grok   : -1.07 +/- 0.04  (etalambda t clock, expected ~-1)
Two clocks: the RAW PR crash is weakly lambda-dependent (~0); every centered / weight-space crash rides the etalambda t clock (~-1) with t_grok.

Threshold sensitivity (theta in [10, 15, 20]): theta=10: slope(t*_JmI)=+0.00, slope(t_grok)=-1.07 | theta=15: slope(t*_JmI)=-0.03, slope(t_grok)=-1.07 | theta=20: slope(t*_JmI)=-0.07, slope(t_grok)=-1.07

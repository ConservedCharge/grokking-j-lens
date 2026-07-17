Scale sanity (Frobenius norms), theta = 15:
lambda | t*(J-I) | ||J-I|| @t* | plateau ||J-I|| | ratio | ||M|| @t* | ||W_U|| @t*
0.25 | 1368 | 25.5 | 25.5 | 1.00 | 88.7 | 20.3
0.5 | 1436 | 24.3 | 24.3 | 1.00 | 91.3 | 20
1 | 1833 | 17.9 | 19.3 | 0.93 | 68.7 | 19.4
2 | 2339 | 11.3 | 18.6 | 0.61 | 46.3 | 16.2
4 | 972 | 19.1 | 19.1 | 1.00 | 62.7 | 13.6

No caveat: ||J_mid-I||_F at the crash stays >= 10% of its pre-crash plateau for every lambda -- PR is measured on a matrix of non-trivial scale.

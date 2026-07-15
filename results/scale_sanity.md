Scale sanity (Frobenius norms), theta = 15:
lambda | t*(J-I) | ||J-I|| @t* | plateau ||J-I|| | ratio | ||M|| @t* | ||W_U|| @t*
0.25 | 1442 | 21.7 | 21.7 | 1.00 | 70.5 | 20
0.5 | 1442 | 25.1 | 25.1 | 1.00 | 97.3 | 20
1 | 1919 | 20.2 | 20.2 | 1.00 | 86.7 | 18.8
2 | 2323 | 11.3 | 18.6 | 0.61 | 46 | 16.3
4 | 985 | 19.6 | 19.6 | 1.00 | 65.8 | 13.4

No caveat: ||J_mid-I||_F at the crash stays >= 10% of its pre-crash plateau for every lambda -- PR is measured on a matrix of non-trivial scale.

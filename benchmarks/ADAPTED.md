# Equations solved in an adapted form

Nine of the 42 equations in Appendix B of Comput. Phys. Commun. 327 (2026) 110255 do not have the printed solution in their printed form.
The form solved here has it. The table gives the largest residual of the printed solution in both forms (`check_adapted.py`, Gauss quadrature without the package).
The released code of the reference (`examples/usage.ipynb`, commit 4800718) contains two of the nine equations, and both in the form used here.
The last three columns are relative L2 errors of PINNIES: the published value, and the median and the smallest one of three runs of the released package on the form used here (`baseline/run_adapted.py`). They are the numbers of Table 3 of the paper.

| Name | Place | Printed form | Form solved | Difference | Released code | Residual, printed | Residual, solved | PINNIES, published | PINNIES, median of the reruns | PINNIES, best rerun |
|---|---|---|---|---|---|---|---|---|---|---|
| ID2 | B.2, second row | `u'' = S + int_0^1 u dt` | `u' = S + int_0^1 u dt` | order of the derivative | not contained | 1.4e+00 | 2e-16 | 1.9e-04 | 1.2e-06 | 1.6e-07 |
| S1 | B.3, first system | `second equation: ... + int_0^pi (u1 + u2) dt` | `second equation: ... + int_0^pi (u1 - u2) dt` | sign of one kernel | not contained | 4.0e+00 | 7e-14 | 1.5e-04 | 1.3e-04 | 1.1e-04 |
| S4 | B.3, fourth system | `u1'' = S1 + int (x - t)(u1 + u2) dt, u2'' = S2 + int (x + t)(u1 + u2) dt` | `u1'' = S1 + int (x - t)(u1 - u2) dt, u2'' = S2 + int (x + t)(u1 - u2) dt` | sign of the kernels of u2 | not contained | 5.1e+00 | 5e-15 | 6.3e-05 | 4.0e-07 | 2.7e-07 |
| M2 | B.4, second row | `kernel exp(r s)` | `kernel r exp(s)` | form of the kernel | used form | 2.7e-02 | 2e-14 | 7.6e-04 | 1.9e-03 | 1.3e-03 |
| M3 | B.4, row 3 | `u = S + int int K u, K = exp(x + y + r + s)` | `u = S - int int K u, K = exp(x + y + r + s)` | sign of the integral | used form | 8.4e+02 | 2e-12 | 5.1e-03 | 8.8e-04 | 3.0e-04 |
| M4 | B.4, row 4 | `u = S + int int K u, K = exp(x + y)` | `u = S - int int K u, K = exp(x + y)` | sign of the integral | not contained | 1.2e+02 | 1e-14 | 6.2e-03 | 1.8e-04 | 1.7e-04 |
| M5 | B.4, row 5 | `u = S + int int K u, K = exp(y)` | `u = S - int int K u, K = exp(y)` | sign of the integral | not contained | 4.4e+01 | 5e-15 | 3.0e-03 | 1.4e-04 | 1.6e-05 |
| M6 | B.4, row 6 | `u = S + int int K u, K = exp(x)` | `u = S - int int K u, K = exp(x)` | sign of the integral | not contained | 1.6e+01 | 2e-15 | 1.7e-03 | 4.0e-05 | 3.5e-05 |
| M7 | B.4, row 7 | `u = S + int int K u, K = 1` | `u = S - int int K u, K = 1` | sign of the integral | not contained | 6.0e+00 | 7e-16 | 8.2e-04 | 2.9e-05 | 1.3e-05 |

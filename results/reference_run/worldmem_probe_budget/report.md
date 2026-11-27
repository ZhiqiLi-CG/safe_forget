# WorldMem Probe-Budget Curve

This offline replay limits each candidate witness to the first K cached executable probes, then rebuilds the same certificate gate and impacted-question retrieval frontier.

| Probe limit | Probe rows | Row fraction | Preserved witnesses | Unsafe deletion | SafeForget R@5 | Fraction of full R@5 | SafeForget vs fail-only | Typed route R@5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 439 | 0.163 | 177 | 0.625 | 0.2410 | 0.699 | +0.0352 | 0.2144 |
| 2 | 878 | 0.326 | 299 | 0.338 | 0.3427 | 0.994 | +0.0876 | 0.3263 |
| 3 | 1317 | 0.489 | 300 | 0.338 | 0.3427 | 0.994 | +0.0876 | 0.3263 |
| all | 2693 | 1.000 | 303 | 0.327 | 0.3449 | 1.000 | +0.0876 | 0.3296 |

# Scaler Methods: Demonstration Suite

## Overview

This folder holds the C++ example for column-wise scaling and normalization in the `ml_methods` module. Both scalers
subtract a center $c_j$ from every column of $\boldsymbol{X} \in \mathbb{R}^{n \times p}$ and divide it by a scale
$s_j$,

```math
\tilde{\boldsymbol{x}}_j = \frac{\boldsymbol{x}_j - c_j \mathbf{1}}{s_j},
```

where $c_j$ is the column mean with centering on and 0 with centering off. `ZScoreScaler` divides by the root mean
square around that center, which is the standard deviation with centering on, and `LpNormScaler` divides by the
$L_2$- or $L_1$-norm of the centered column. The preprocessing prepares the features for penalized regression and
other numerical linear-algebra workflows.

The folder has one demo, `demo_mlm_scaler_01/`, with the source file and a README that walks through the console
output. It compares the `center` and `scale` switches of both scalers, checks the inverse transform, saves and reloads
a fitted scaler and scales a memory-mapped matrix of 16 GB, so the disk needs that much free space. The demo prints to
the console only. The Python and R packages have the same demo in
[Python/ml_methods/scaler_methods/](../../../Python/ml_methods/scaler_methods/README.md) and
[R/ml_methods/scaler_methods/](../../../R/ml_methods/scaler_methods/README.md).

---

## Demos

| Folder | Purpose |
| ------ | ------- |
| [`demo_mlm_scaler_01/`](demo_mlm_scaler_01/) | `ZScoreScaler` and `LpNormScaler` under the center and scale switches, with inverse transforms, serialization and memory-mapped usage |

---

## Running

From the repository root, after `cmake --preset release && cmake --build --preset release-build` in `cpp/`:

```bash
cpp/build/release/bin/ml_methods/scaler_methods/demo_mlm_scaler_01/demo_mlm_scaler_01
```

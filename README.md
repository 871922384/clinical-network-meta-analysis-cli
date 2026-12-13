# clinical-network-meta-analysis-cli

**Zero-dependency frequentist graph-theoretical network meta-analysis in Python 3.10+, cross-checked against R 4.6.1 and `netmeta` 3.9.0.**

[![CI](https://github.com/871922384/clinical-network-meta-analysis-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/871922384/clinical-network-meta-analysis-cli/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![R 4.6.1](https://img.shields.io/badge/R-4.6.1-1f65b7.svg)](tests/r_verify.R)
[![Zero dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](pyproject.toml)

![Network geometry of the synthetic five-treatment network](gallery/network_geometry_demo.svg)

> **Methodological tool only.** This package is for research methodology and
> statistical education. It is not a medical device, gives no diagnosis,
> prognosis, treatment or prescribing advice, and ships only 100% synthetic
> teaching data marked `synthetic_demo_only`. It contains no real patient
> records and makes no claim about any real product.

A network meta-analysis (NMA) combines direct and indirect evidence into one
consistent set of all-pairs treatment effects. This package implements the
frequentist **electrical-network / graph-theoretical** formulation of Rücker
(2012) using only the Python standard library: no NumPy, SciPy, pandas,
statsmodels, matplotlib or networkx. Symmetric eigendecomposition, one-sided
Jacobi SVD, the Moore-Penrose pseudoinverse, weighted least squares on the
graph Laplacian, P-scores, node-splitting and SVG rendering are all
implemented and audited here.

## What it computes

- **Contrast-level input** (`studlab`, `treat1`, `treat2`, `TE`, `seTE`) from
  CSV or JSON.
- **Arm-level binary input** (`event1/n1/event2/n2` or long `treat/event/n`)
  converted to log OR, log RR or risk difference.
- **Arm-level continuous input** (`mean1/sd1/n1/mean2/sd2/n2` or long
  `treat/mean/sd/n`) converted to mean difference or Hedges' g SMD.
- **Exact multi-arm adjustment**: a k-arm trial contributes k−1 degrees of
  freedom, never k(k−1)/2, via the Rücker (2012) Moore-Penrose rule.
- **Common-effect and random-effects models** with the generalised
  DerSimonian–Laird (method-of-moments) τ².
- **Full league table**: estimate, SE, 95% CI, z and p for every pair, in
  Markdown, LaTeX, HTML, CSV and JSON.
- **Heterogeneity decomposition**: total Q, within-design Q, between-design Q,
  degrees of freedom, p-values, I² and τ².
- **P-score ranking** (Rücker & Schwarzer 2015), the deterministic frequentist
  analogue of SUCRA.
- **Back-calculation node-splitting** with direct, indirect, difference,
  z and p for every closed loop.
- **Connectivity check** that names the disconnected components instead of
  returning `NaN`.
- **Deterministic SVG figures**: network geometry, forest plot vs the
  reference, and a rankogram / P-score bar chart.
- **Methods-paragraph generator** for PRISMA-NMA manuscripts, built only from
  computed values.

## Install

```bash
python3 -m pip install .
clinical-nma --version
```

Or run from a checkout without installing:

```bash
PYTHONPATH=src python3 -m clinical_nma.cli --version
```

Requirements: Python ≥ 3.10. Runtime dependencies: **none**.

## Quick start

```bash
# Fit the network, print heterogeneity, ranking and league table
clinical-nma fit data/network_nma_synthetic.csv \
  --reference Placebo --model re --format md \
  --network-svg gallery/network_geometry_demo.svg \
  --forest-svg gallery/forest_demo.svg \
  --rankogram-svg gallery/rankogram_demo.svg

# League table only; --exp adds direct estimates in the upper triangle
clinical-nma league data/network_nma_synthetic.csv --exp --format latex

# Direct versus indirect evidence on every closed loop
clinical-nma nodesplit data/network_nma_synthetic.csv --model fe --format json

# Methods paragraph plus references
clinical-nma methods data/network_nma_synthetic.csv --references

# Connectivity and design diagnostics
clinical-nma diagnostics data/network_nma_synthetic.csv --format json
```

### Input layouts

| Layout | Required columns | Effect measure |
|---|---|---|
| Contrast | `studlab, treat1, treat2, TE, seTE` | `GEN` by default; override with `--measure OR/RR/RD/MD/SMD` |
| Wide binary | `studlab, treat1, treat2, event1, n1, event2, n2` | `OR` (default), `RR`, `RD` |
| Wide continuous | `studlab, treat1, treat2, mean1, sd1, n1, mean2, sd2, n2` | `MD` (default), `SMD` |
| Long binary | `studlab, treat, event, n` | `OR` (default), `RR`, `RD` |
| Long continuous | `studlab, treat, mean, sd, n` | `MD` (default), `SMD` |

Column aliases are accepted (`study`, `treatment1`, `effect`, `se`, `event`,
`total`, `e1`, `m1`, `s1`, …). Header comments beginning with `#` are
ignored, so the bundled `synthetic_demo_only` marker is safe. JSON input is a
non-empty array of records, or an object with a `studies`, `rows`, `data` or
`records` array.

Wide and long arm-level layouts are equivalent: the engine reconstructs every
pairwise contrast, including the extra pair of a three-arm trial, from the
arm summaries. In contrast format a multi-arm study must list every pairwise
comparison; the engine then uses the supplied variances directly.

### Output formats

`md`, `latex` (booktabs), `html` (Word-friendly three-line table), `csv` and
`json`. JSON floats are quantised to 12 significant digits and non-finite
values become `null`, so artefacts are byte-identical across macOS and Linux.

## Python API

```python
from clinical_nma import load_network, fit_network, node_split
from clinical_nma.formatters import league_table
from clinical_nma.svg_plots import network_geometry_svg, forest_svg, rankogram_svg

net = load_network("data/network_nma_synthetic.csv", reference="Placebo")
fit = fit_network(net, model="re", small_values="good")

print(fit.tau2)                              # 0.0441782244258
print(fit.Q, fit.Q_within, fit.Q_between)    # 14.2253 6.9033 7.3220
print(fit.pscores["Drug_D"])                 # 0.946434720744

effect, se, low, high = fit.estimate("Drug_C", "Placebo")
print(effect, low, high)                     # log OR and 95% CI

print(league_table(fit, "md", show_direct=True))
open("network.svg", "w").write(network_geometry_svg(net))
open("forest.svg", "w").write(forest_svg(fit))
open("rankogram.svg", "w").write(rankogram_svg(fit))

for row in node_split(net, model="re"):
    print(row.treat1, row.treat2, row.diff, row.p)
```

All results are plain Python objects (`FitResult`, `NodeSplitRow`) and can be
serialised with `fit_payload()` or `league_payload()`.

## Method

### Graph and Laplacian

For study *s* with *k* arms, let *B* be the pairwise-contrast incidence matrix,
*y* the observed contrasts and *v* their variances. The adjusted edge
variances follow Rücker (2012):

```
R    = diag(diag(Bᵀ diag(v) B)) − Bᵀ diag(v) B
Lₜ   = −0.5 · BᵀB · R · BᵀB / k²
L    = Lₜ⁺
W    = diag(diag(L)) − L
v_adj(i,j) = 1 / W(i,j)
```

Stacking all studies gives the weighted Laplacian and its pseudoinverse:

```
L = Xᵀ W X          θ̂ = L⁺ Xᵀ W y          Cov(θ̂) = L⁺
Var(θ̂ᵢ − θ̂ⱼ) = L⁺ᵢᵢ + L⁺ⱼⱼ − 2L⁺ᵢⱼ
```

`L⁺` comes from a symmetric Jacobi eigendecomposition; only numerically zero
eigenvalues are dropped. Reported treatment effects are centred on the
reference treatment, matching `netmeta`.

### Fixed and random effects

Common effects use the weights above. The generalised DerSimonian–Laird
between-study variance is

```
Q  = yᵀWy − bᵀθ̂,        b = XᵀWy
df = Σ_s (k_s − 1) − (K − 1)
Ω  = (BBᵀ) ∘ (E/2),     E_ij = 1 if rows i,j belong to the same study
τ² = max(0, (Q − df) / tr((I − H) Ω W)),   H = X L⁺ Xᵀ W
```

Without multi-arm trials Ω = I and the denominator is the familiar
`tr((I − H)W)`; the Ω correction is what keeps τ² identical to `netmeta`.
Random effects add τ² to every within-study variance and repeat the multi-arm
adjustment on the inflated variances.

### Q decomposition

Studies are grouped by **design** (the set of treatments in a study). Each
design is fitted separately:

```
Q_total = Q_within (heterogeneity within designs) + Q_between (inconsistency)
df_total = df_within + df_between
```

Every component gets a χ² p-value and an I².

### P-scores

For treatment *i*, with *K* treatments and Φ the standard normal CDF:

```
P_i = 1/(K−1) · Σ_{j≠i} Φ( ±(θ̂ᵢ − θ̂ⱼ) / SE(θ̂ᵢ − θ̂ⱼ) )
```

`--small-values good` treats smaller effects as better; `bad` reverses the
sign. P-scores always sum to `K/2`.

### Node-splitting

For every edge with both direct and indirect evidence:

```
P = Var(network) / Var(direct)
indirect     = (θ̂_network − P · θ̂_direct) / (1 − P)
SE(indirect) = SE(network) / sqrt(1 − P)
diff = direct − indirect,   SE(diff) = sqrt(SE_direct² + SE_indirect²)
z = diff / SE(diff),        p = 2Φ(−|z|)
```

This is the `netmeta` SIDE back-calculation; for a three-node triangle it
reduces exactly to the classical Bucher indirect estimate.

### Effect conversion

Binary: log OR and log RR use the 0.5 continuity correction when any cell is
zero; risk difference uses the uncorrected risks. Continuous: mean difference
uses `sd₁²/n₁ + sd₂²/n₂`; Hedges' g uses the exact small-sample factor
`J(df) = Γ(df/2) / (√(df/2) Γ((df−1)/2))` and variance
`1/n₁ + 1/n₂ + g² K(df)` with `K(df) = 1 − (df−2)/(df J(df)²)`. Multi-arm
continuous studies use one pooled SD across all arms of the study so the
standardised effects share a common scale.

## Figures

| Figure | File |
|---|---|
| Network geometry | [`gallery/network_geometry_demo.svg`](gallery/network_geometry_demo.svg) |
| Forest plot vs reference | [`gallery/forest_demo.svg`](gallery/forest_demo.svg) |
| Rankogram / P-score bars | [`gallery/rankogram_demo.svg`](gallery/rankogram_demo.svg) |

Node area is proportional to total sample size, edge width to the number of
direct studies, and multi-arm edges are dashed. Every coordinate is snapped
to six decimals before two-decimal formatting, so the committed bytes are
reproducible on x86_64 and ARM64. CI re-renders the gallery and fails on any
byte difference.

## R cross-check

`tests/r_verify.R` is an independent base-R implementation of the core
(`svd()`, `pnorm()`, `qnorm()` only). It writes
`tests/r_reference_nma.json` for the Python tests. When `netmeta` is
installed, it additionally compares τ², Q total/within/between, common- and
random-effect estimates and P-scores against `netmeta` and fails if any
absolute difference exceeds `1e-8`.

```bash
Rscript tests/r_verify.R data/network_nma_synthetic.csv tests/r_reference_nma.json
python3 -m unittest discover -s tests -v -k RCrossCheck
```

On the bundled demo with R 4.6.1 and netmeta 3.9.0 the maximum absolute
difference across those quantities is below `1e-13`; the script reports the
exact value.

## Synthetic data

`data/network_nma_synthetic.csv` is **100% fabricated** and carries the
`synthetic_demo_only` marker:

- 12 synthetic studies and 5 interventions (`Placebo`, `Drug_A` … `Drug_D`);
- 14 pairwise comparisons across 8 edges;
- exactly one three-arm trial (`S12`: Placebo, Drug_A, Drug_C);
- three closed loops (`Placebo–A–B`, `Placebo–A–C`, `A–B–C`);
- no real patients, trial identifiers or drug effects.

Additional synthetic fixtures cover wide binary, wide continuous, long
continuous and JSON contrast input. The binary fixtures reproduce the same
network, which is how the arm-level and contrast-level paths are tested
against each other.

## Tests and CI

```bash
python3 -m unittest discover -s tests -v
```

The suite contains more than 300 unit tests covering linear algebra,
distribution functions, effect conversion, every input layout, malformed
data, multi-arm adjustment, two- to four-arm networks, Q decomposition,
P-score bounds, node-splitting, league-table symmetry, all output formats,
SVG determinism, CLI exit codes, compliance scanning and the R cross-check.

CI runs Python 3.10, 3.11 and 3.12, builds a wheel, smoke-tests all
subcommands in a clean virtual environment, re-renders the gallery and runs
the R verification job.

## Reproducing every artefact

```bash
python3 scripts/build_gallery.py
git diff --exit-code -- gallery
python3 -m unittest discover -s tests -v
python3 -m build --wheel
```

## Limitations

- Only a **frequentist** framework is implemented; there is no Bayesian MCMC.
- Multi-arm contrast input must list every pairwise comparison. Use the
  wide or long arm-level layouts when only basic comparisons are available.
- Network meta-regression, component NMA, dose-response models and
  individual-patient-data NMA are out of scope.
- P-scores rank treatments; they do not establish superiority or clinical
  benefit. Always report confidence intervals and certainty assessments.
- The package is a methodology tool, not a substitute for a registered
  systematic-review protocol, risk-of-bias assessment or clinical review.

## References

1. Rücker G. Network meta-analysis, electrical networks and graph theory.
   *Research Synthesis Methods* 2012;3(4):312–324. doi:10.1002/jrsm.1058.
2. Rücker G, Schwarzer G. Ranking treatments in frequentist network
   meta-analysis works without resampling methods. *BMC Medical Research
   Methodology* 2015;15:58. doi:10.1186/s12874-015-0060-8.
3. Bucher HC, Guyatt GH, Griffith LE, Walter SD. The results of direct and
   indirect treatment comparisons in meta-analysis of randomized controlled
   trials. *Journal of Clinical Epidemiology* 1997;50:683–691.

## 中文摘要

**零依赖频率学派图论网状 Meta 分析工具库**，复现 Rücker (2012) 的电网络方法，
并与 R 4.6.1 + netmeta 3.9.0 逐项对账（τ²、Q、合并效应、P-score 差异均小于
`1e-8`）。支持对比级与臂级输入、多臂试验伪逆降权、固定/随机效应、全两两联赛表、
Q 总/设计内/设计间分解、I²、τ²、P-score 排序、节点劈裂、连通性检查、三种
字节级确定性 SVG 图，以及可直接用于 PRISMA-NMA 论文的方法学段落生成器。

```bash
python3 -m pip install .
clinical-nma fit data/network_nma_synthetic.csv --model re --format md \
  --network-svg gallery/network_geometry_demo.svg \
  --forest-svg gallery/forest_demo.svg \
  --rankogram-svg gallery/rankogram_demo.svg
clinical-nma league data/network_nma_synthetic.csv --exp --format latex
clinical-nma nodesplit data/network_nma_synthetic.csv --model re --format json
```

全部示例数据均为 100% 合成（`synthetic_demo_only`），不含真实患者信息，不构成
医疗诊断、治疗建议或药物推荐。

## License

MIT © 2026 Rex. See [LICENSE](LICENSE).

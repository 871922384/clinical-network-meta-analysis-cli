# clinical-network-meta-analysis-cli

**Zero-dependency frequentist graph-theoretical network meta-analysis (Rücker 2012) — in Python, with an R 4.6.1 cross-check.**

[![CI](https://github.com/871922384/clinical-network-meta-analysis-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/871922384/clinical-network-meta-analysis-cli/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![R 4.6.1](https://img.shields.io/badge/R-4.6.1-1f65b7.svg)](examples/r_nma_cross_check.R)
[![Zero dependencies](https://img.shields.io/badge/dependencies-zero-brightgreen.svg)](pyproject.toml)

![Network geometry of the synthetic five-treatment network](gallery/network_geometry_demo.svg)

![P-score forest plot against the reference treatment](gallery/pscore_forest_demo.svg)

A network meta-analysis (NMA) combines direct and indirect evidence into one
consistent set of all-pairs treatment effects. This package implements the
frequentist **electrical-network / graph-theoretical** formulation of Rücker
(2012) with nothing outside the Python standard library: no NumPy, SciPy,
pandas, statsmodels or plotting packages. Every operation — symmetric
eigendecomposition, one-sided Jacobi SVD, Moore-Penrose pseudoinverse,
weighted least squares on the graph Laplacian, P-scores, node-splitting and
SVG rendering — is implemented and audited here.

The same numbers are reproduced by a base-R script on R 4.6.1 and compared
with `netmeta` 3.9.0 in CI.

```bash
python3 -m pip install .
nma-calc fit data/network_nma_synthetic.csv --reference Placebo \
  --model re --format md \
  --network-svg gallery/network_geometry_demo.svg \
  --forest-svg gallery/pscore_forest_demo.svg
```

> **Methodological tool only.** Everything here is for research methodology
> and statistical education. The package is not a medical device, gives no
> diagnosis or treatment advice, and ships only 100% synthetic teaching data
> marked `synthetic_demo_only`. It contains no real patient records.

---

## Contents

- [Why graph theory](#why-graph-theory)
- [Method](#method)
- [Install](#install)
- [Command line](#command-line)
- [Python API](#python-api)
- [League table](#league-table)
- [P-score ranking](#p-score-ranking)
- [Heterogeneity and inconsistency](#heterogeneity-and-inconsistency)
- [Node-splitting](#node-splitting)
- [R 4.6.1 precision cross-check](#r-461-precision-cross-check)
- [Synthetic data](#synthetic-data)
- [Reproducing every artefact](#reproducing-every-artefact)
- [Search guide in eight languages](#search-guide-in-eight-languages)
- [Ecosystem: 25 repositories](#ecosystem-25-repositories)
- [Method statement](#method-statement)
- [中文主文档](#中文主文档)
- [Citing](#citing)
- [License](#license)

---

## Why graph theory

A network of treatments is a graph: vertices are interventions, edges are
randomised comparisons. Electric networks give the exact algebra. Inject a
unit current at treatment *i* and withdraw it at *j*; the voltage difference
is the NMA treatment contrast, and the effective resistance is its variance.
The Laplacian of the weighted graph is the information matrix, so one
Moore-Penrose pseudoinverse produces **all** pairwise estimates and their
covariances at once.

The practical traps this package handles explicitly:

1. **Multi-arm trials.** A three-arm trial contributes two independent
   contrasts, not three. Treating its three pairwise rows as independent
   double-counts evidence and shrinks confidence intervals. The exact
   Rücker adjustment below reweights every edge with a pseudoinverse so the
   trial contributes exactly *k − 1* degrees of freedom.
2. **Disconnected networks.** Two components cannot be compared; the CLI
   stops with an explicit list of components instead of returning `NaN`.
3. **Inconsistency.** Total heterogeneity is split into within-design and
   between-design components, and every closed loop is tested by
   back-calculation node-splitting.
4. **Ranking.** P-scores are the deterministic frequentist analogue of
   SUCRA: no simulation, no MCMC, exact normal-tail arithmetic.

## Method

### Network and Laplacian

For study *s* with *k* arms, let *B* be the pairwise-contrast incidence
matrix, *y* the observed contrasts and *V* their covariance. The adjusted
edge variances are computed exactly as in Rücker (2012):

```
R   = diag(diag(Bᵀ diag(v) B)) − Bᵀ diag(v) B
Lₜ  = −0.5 · BᵀB · R · BᵀB / k²
L   = Lₜ⁺
W   = diag(diag(L)) − L
v_adj(i,j) = 1 / W(i,j)
```

Stacking all studies gives the weighted Laplacian and its pseudoinverse:

```
L = Xᵀ W X          θ̂ = L⁺ Xᵀ W y          Cov(θ̂) = L⁺
Var(θ̂ᵢ − θ̂ⱼ) = L⁺ᵢᵢ + L⁺ⱼⱼ − 2L⁺ᵢⱼ
```

`L⁺` is computed from a symmetric Jacobi eigendecomposition; the
pseudoinverse drops only numerically zero eigenvalues.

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
`tr((I − H)W)`; with multi-arm trials the Ω correction is what keeps τ²
identical to `netmeta`. Random effects add τ² to every within-study variance
and repeat the multi-arm adjustment on the inflated variances.

### Q decomposition

Studies are grouped by **design** (the set of treatments in a study). Each
design is fitted separately, giving

```
Q_total = Q_within (heterogeneity within designs) + Q_between (inconsistency)
df_total = df_within + df_between
```

with a χ² p-value and I² for every component.

### P-score

For treatment *i*, with *K* treatments and Φ the standard normal CDF:

```
P_i = 1/(K−1) · Σ_{j≠i} Φ( ±(θ̂ᵢ − θ̂ⱼ) / SE(θ̂ᵢ − θ̂ⱼ) )
```

`--small-values good` uses `Φ((θ̂ⱼ − θ̂ᵢ)/SE)` (smaller effects are better);
`--small-values bad` reverses the sign. P-scores always sum to `K/2`.

### Node-splitting (back-calculation)

For every edge with both direct and indirect evidence:

```
P = Var(network) / Var(direct)
indirect   = (θ̂_network − P · θ̂_direct) / (1 − P)
SE(indirect) = SE(network) / sqrt(1 − P)
diff = direct − indirect,   SE(diff) = sqrt(SE_direct² + SE_indirect²)
z = diff / SE(diff),        p = 2Φ(−|z|)
```

This is the `netmeta` SIDE back-calculation; for a three-node triangle it
reduces exactly to the classical Bucher indirect estimate.

## Install

```bash
# from a checkout, no dependency resolution needed
python3 -m pip install .

# or run straight from the source tree
PYTHONPATH=src python3 -m nma_calc.cli --version
```

Requirements: Python ≥ 3.10. Runtime dependencies: **none**.

## Command line

Three subcommands cover the whole workflow.

```bash
# 1. Fit the network; print heterogeneity, ranking and the league table
nma-calc fit data/network_nma_synthetic.csv \
  --reference Placebo --model re --small-values good --format md \
  --network-svg gallery/network_geometry_demo.svg \
  --forest-svg gallery/pscore_forest_demo.svg

# 2. League table only; --exp adds direct estimates in the upper triangle
nma-calc league data/network_nma_synthetic.csv --model re --exp --format latex

# 3. Direct versus indirect evidence on every closed loop
nma-calc nodesplit data/network_nma_synthetic.csv --model re --format json
```

Accepted CSV layouts:

```text
contrast level:  study,treat1,treat2,effect,se[,n1,n2]
arm level:       study,treat,events,n
```

Arm-level binary data are converted to log odds ratios with a 0.5 continuity
correction applied to the whole study when any cell is zero. A multi-arm
study at contrast level must list **every** pairwise comparison; the package
then reconstructs the exact covariance and applies the same pseudoinverse
adjustment. Header comments starting with `#` are ignored, so the bundled
`synthetic_demo_only` marker is safe.

Output formats: `md`, `latex` (booktabs), `html` (three-line table that
pastes cleanly into Word), `csv`, `json`. JSON floats are quantised to 12
significant digits and non-finite values become `null`, so artefacts are
byte-identical across macOS and Linux.

## Python API

```python
from nma_calc import load_network, fit_network, node_split
from nma_calc.formatters import league_table
from nma_calc.svg_plots import network_geometry_svg, pscore_forest_svg

net = load_network("data/network_nma_synthetic.csv", reference="Placebo")
fit = fit_network(net, model="re", small_values="good")

print(fit.tau2)                          # 0.0441782244258
print(fit.Q, fit.Q_within, fit.Q_between)
print(fit.pscores["Drug_D"])             # 0.946434720744

effect, se, low, high = fit.estimate("Drug_C", "Placebo")
print(effect, low, high)                 # log OR and 95% CI

print(league_table(fit, "md", show_direct=True))
open("network.svg", "w").write(network_geometry_svg(net))
open("forest.svg", "w").write(pscore_forest_svg(fit))

for row in node_split(net, model="re"):
    print(row.treat1, row.treat2, row.diff, row.p)
```

All results are plain Python objects (`FitResult`, `NodeSplitRow`) and can be
serialised with `nma_calc.graph_nma.fit_payload()`.

## League table

The lower triangle contains the NMA estimate for **row versus column**; the
upper triangle (with `--exp`) contains the direct estimate for the same
orientation; the diagonal names the treatment. For odds ratios the cells are
back-transformed; for generic contrast data they stay on the analysis scale.

```bash
nma-calc league data/network_nma_synthetic.csv --exp --format md
```

The bundled gallery table is generated by `scripts/build_gallery.py` and
lives at [`gallery/league_table_demo.md`](gallery/league_table_demo.md).
LaTeX output uses `\toprule`, `\midrule`, `\bottomrule`; HTML output uses a
Word-friendly three-line table with no external CSS.

## P-score ranking

The synthetic demo ranks `Drug_D` first (P = 0.9464), then `Drug_C`
(0.6982), `Drug_A` (0.4784), `Drug_B` (0.3755) and `Placebo` (0.0015). With
`--small-values bad` every score becomes `1 − P`, which is useful when
larger values are beneficial.

## Heterogeneity and inconsistency

The demo network (12 studies, 14 comparisons, one three-arm trial) gives

| Component | Q | df | p | I² |
|---|---:|---:|---:|---:|
| Total | 14.225 | 9 | 0.1145 | 36.7% |
| Within designs | 6.903 | 3 | 0.0750 | 56.5% |
| Between designs | 7.322 | 6 | 0.2921 | 18.1% |

and τ² = 0.044178. The identity `Q_total = Q_within + Q_between` is asserted
to 1e-12 in the test suite.

## Node-splitting

Eight edges have direct evidence; all eight also have an indirect path. The
demo's `Drug_A` vs `Placebo` edge shows the largest disagreement:

| Comparison | k | Direct OR | Indirect OR | Ratio of ORs | p |
|---|---:|---|---|---|---:|
| Drug_A vs Placebo | 3 | 0.52 (0.39–0.70) | 0.82 (0.54–1.25) | 0.63 (0.38–1.06) | 0.080 |

## R 4.6.1 precision cross-check

`examples/r_nma_cross_check.R` re-implements the whole core in base R
(`svd()`, `pnorm()`, `qnorm()` only) and writes
`tests/r_reference_nma.json`. CI runs it on R 4.6.1 and then compares every
number with Python. Live comparison against **netmeta 3.9.0** on the same
demo:

| Quantity | Python vs netmeta 3.9.0 (R 4.6.1) | Max absolute difference |
|---|---|---:|
| τ² (generalised DL) | identical | 2.1e-17 |
| Q total | identical | 3.6e-15 |
| Common-effect log effects | identical | 4.0e-15 |
| Random-effect log effects | identical | 8.9e-16 |
| P-scores (FE and RE) | identical | 4.8e-10\* |
| Node-split indirect effect | identical | 1.7e-15 |
| Q within/between vs base-R script | identical | 1.1e-14 |

\* `netmeta::netrank()` prints 10 decimals; the residual is print precision,
not algorithmic difference. Reproduce locally:

```bash
Rscript examples/r_nma_cross_check.R
python3 -m unittest discover -s tests -v -k RCrossCheck
```

The comparison script also documents the only deliberate convention: the
common-effect node-splitting table is bit-identical to `netmeta`; the
random-effects table uses a DerSimonian–Laird τ² for the direct evidence and
the network's generalised DL τ² for the network estimate.

## Synthetic data

`data/network_nma_synthetic.csv` is **100% fabricated** and carries the
`synthetic_demo_only` marker:

- 12 synthetic studies, 5 interventions (`Placebo`, `Drug_A` … `Drug_D`);
- 14 pairwise comparisons across 8 edges;
- exactly one three-arm trial (`S12`: Placebo, Drug_A, Drug_C);
- three closed loops (`Placebo–A–B`, `Placebo–A–C`, `A–B–C`);
- no real patients, no real trial identifiers, no real drug effects.

`data/contrast_level_synthetic.csv` expresses the same network as 14
contrast-level log odds ratios. Fitting the two files agrees to 3.3e-13,
which is the test that proves the multi-arm covariance reconstruction.

## Reproducing every artefact

```bash
python3 scripts/build_gallery.py
git diff --exit-code -- gallery
python3 -m unittest discover -s tests -v
python3 -m build --wheel
```

The two SVGs and the Markdown league table are regenerated from the same
synthetic CSV; CI fails if the committed bytes change.

## Search guide in eight languages

**English** — network meta-analysis, indirect treatment comparison, mixed
treatment comparison, multi-arm trial, league table, P-score, SUCRA,
node-splitting, inconsistency, graph theory, Laplacian, pseudoinverse,
frequentist, reproducibility.

**简体中文** — 网状 Meta 分析、间接比较、多臂试验、联赛表、P 评分、
节点劈裂、不一致性、图论、拉普拉斯矩阵、伪逆、频率学派、可复现。

**日本語** — ネットワークメタアナリシス、間接比較、多アーム試験、
リーグテーブル、Pスコア、ノードスプリッティング、非一貫性、グラフ理論、
ラプラシアン、擬似逆行列、頻度論、再現性。

**Español** — metanálisis en red, comparación indirecta, ensayo multi-brazo,
tabla de liga, puntuación P, descomposición de nodos, inconsistencia,
teoría de grafos, laplaciano, pseudoinversa, frecuentista, reproducibilidad.

**Deutsch** — Netzwerk-Metaanalyse, indirekter Vergleich, Multi-Arm-Studie,
Liga-Tabelle, P-Score, Node-Splitting, Inkonsistenz, Graphentheorie,
Laplace-Matrix, Pseudoinverse, frequentistisch, Reproduzierbarkeit.

**한국어** — 네트워크 메타분석, 간접비교, 다중군 시험, 리그 테이블,
P-점수, 노드 분할, 비일관성, 그래프 이론, 라플라시안, 유사역행렬,
빈도주의, 재현성.

**Français** — méta-analyse en réseau, comparaison indirecte, essai
multi-bras, tableau de ligue, score P, décomposition de nœuds, incohérence,
théorie des graphes, laplacien, pseudo-inverse, fréquentiste,
reproductibilité.

**Português** — meta-análise em rede, comparação indireta, ensaio
multi-braço, tabela de liga, escore P, decomposição de nós, inconsistência,
teoria dos grafos, laplaciano, pseudoinversa, frequentista,
reprodutibilidade.

## Ecosystem: 25 repositories

1. [clinical-network-meta-analysis-cli](https://github.com/871922384/clinical-network-meta-analysis-cli) — this repository: graph-theoretical NMA.
2. [meta-analysis-calculator-cli](https://github.com/871922384/meta-analysis-calculator-cli) — pairwise meta-analysis, forest and funnel plots.
3. [clinical-multiple-testing-fdr-cli](https://github.com/871922384/clinical-multiple-testing-fdr-cli) — FWER/FDR and group-sequential boundaries.
4. [clinical-table1-baseline-cli](https://github.com/871922384/clinical-table1-baseline-cli) — Table 1 baseline summaries.
5. [clinical-regression-models-cli](https://github.com/871922384/clinical-regression-models-cli) — regression models with diagnostics.
6. [clinical-competing-risks-cif-cli](https://github.com/871922384/clinical-competing-risks-cif-cli) — competing risks and CIF.
7. [survival-analysis-km-logrank-cli](https://github.com/871922384/survival-analysis-km-logrank-cli) — Kaplan–Meier and log-rank.
8. [diagnostic-test-accuracy-cli](https://github.com/871922384/diagnostic-test-accuracy-cli) — sensitivity, specificity, ROC.
9. [clinical-agreement-reliability-cli](https://github.com/871922384/clinical-agreement-reliability-cli) — Bland–Altman, ICC, kappa.
10. [clinical-trial-randomization-cli](https://github.com/871922384/clinical-trial-randomization-cli) — randomisation schedules.
11. [clinical-evidence-grading-grade-cli](https://github.com/871922384/clinical-evidence-grading-grade-cli) — GRADE certainty.
12. [clinical-biostatistics-and-reporting-checklists](https://github.com/871922384/clinical-biostatistics-and-reporting-checklists) — CONSORT/STROBE/PRISMA checklists.
13. [medical-sample-size-calculator](https://github.com/871922384/medical-sample-size-calculator) — sample size and power.
14. [propensity-score-matching-cli](https://github.com/871922384/propensity-score-matching-cli) — propensity scores and matching.
15. [missing-data-rubins-rules-cli](https://github.com/871922384/missing-data-rubins-rules-cli) — multiple imputation and Rubin's rules.
16. [clinical-research-figure-templates](https://github.com/871922384/clinical-research-figure-templates) — publication-grade figure templates.
17. [pubmed-doi-open-access-cli](https://github.com/871922384/pubmed-doi-open-access-cli) — DOI/PMID/PMCID resolution.
18. [open-biomedical-oa-journals](https://github.com/871922384/open-biomedical-oa-journals) — open-access journal dataset.
19. [jikeyan-research-mcp](https://github.com/871922384/jikeyan-research-mcp) — research MCP server.
20. [jikeyan-agent-skills](https://github.com/871922384/jikeyan-agent-skills) — clinical research agent skills.
21. [clinical-research-and-shift-templates](https://github.com/871922384/clinical-research-and-shift-templates) — research and shift templates.
22. [awesome-free-clinical-research-tools](https://github.com/871922384/awesome-free-clinical-research-tools) — curated free tools.
23. [awesome-shift-work-schedules-and-ics-templates](https://github.com/871922384/awesome-shift-work-schedules-and-ics-templates) — shift schedule templates.
24. [global-shift-calendars-2027-ics](https://github.com/871922384/global-shift-calendars-2027-ics) — calendar ICS files.
25. [litflow](https://github.com/871922384/litflow) — literature and research-operations workflow.

Methodology pages on jikeyan.cn:

- [Network meta-analysis glossary](https://jikeyan.cn/en/glossary/network-meta-analysis/)
- [Fixed versus random effects](https://jikeyan.cn/en/stats/meta-fixed-vs-random-effects/)
- [Heterogeneity, I² and the Egger test](https://jikeyan.cn/en/stats/meta-heterogeneity-i2-eggertest/)
- [Subgroup and interaction analysis](https://jikeyan.cn/en/stats/subgroup-interaction-analysis/)
- [PRISMA 2020 systematic review](https://jikeyan.cn/en/stats/prisma-2020-systematic-review/)
- [PRISMA checklist](https://jikeyan.cn/checklists/prisma/)
- [PRISMA 2020 flow diagram builder](https://jikeyan.cn/en/tools/prisma-2020-flow-diagram/)
- [Forest plot builder](https://jikeyan.cn/en/tools/forest-plot-builder/)
- [Odds ratio calculator](https://jikeyan.cn/en/tools/odds-ratio-calculator/)
- [P-value / z-score converter](https://jikeyan.cn/en/tools/p-value-z-score-converter/)
- [GRADE evidence certainty](https://jikeyan.cn/en/stats/grade-evidence-certainty/)
- [Biostatistics library](https://jikeyan.cn/biostatistics/)

## Method statement

This repository is a **statistical methodology and teaching tool**. It does
not collect, store or process patient data; it is not a medical device; it
does not provide diagnosis, prognosis, treatment or prescribing advice; and
it makes no claim about the efficacy of any real product. All bundled
records are synthetic, marked `synthetic_demo_only`, and were invented to
exercise the algorithms. Real applications must be designed and interpreted
by qualified systematic-review methodologists, with protocol registration,
risk-of-bias assessment, certainty appraisal and clinical review.

## 中文主文档

**零依赖频率学派图论网状 Meta 分析工具库**，严格复现 Rücker (2012,
*Research Synthesis Methods*) 的电网络方法，并与 R 4.6.1 + netmeta 3.9.0
实跑逐位对账（τ² 差异 2.1e-17，Q 差异 3.6e-15，合并效应差异 4.0e-15）。

- **多臂试验精确降权**：用 Moore-Penrose 伪逆调整每条边的方差，三臂试验
  只贡献 2 个自由度，绝不把 3 个两两比较当作独立证据重复计权。臂级与
  对比级两种输入拟合结果一致到 3.3e-13。
- **固定/随机效应**：`L = XᵀWX`，`θ̂ = L⁺XᵀWy`，`Cov = L⁺`；随机效应采用
  广义 DerSimonian–Laird，`τ² = max(0,(Q−df)/tr((I−H)ΩW))`，其中
  `Ω = (BBᵀ)∘(E/2)` 修正多臂相关。
- **全两两联赛表**：下三角为网状合并效应（行 vs 列），上三角可显示直接
  证据；导出 Markdown、LaTeX `booktabs`、Word 友好三线表 HTML、CSV、JSON。
- **P-score 排序**：`P_i = 1/(K−1) Σ Φ(±(θ̂ᵢ−θ̂ⱼ)/SEᵢⱼ)`，总和恒为 `K/2`。
- **Q 分解**：`Q_total = Q_within + Q_between`，含 df、p、I² 与 τ²。
- **节点劈裂**：对每条同时具有直接与间接证据的边，回算 Direct、Indirect、
  Diff、SE、z 与 p；三角网下与 Bucher 闭式解完全一致。
- **出版级 SVG**：圆环布局网络几何图（节点面积 ∝ 样本量，线宽 ∝ 研究数，
  多臂边高亮）与按 P-score 排序的森林图，字节级确定性。

```bash
python3 -m pip install .
nma-calc fit data/network_nma_synthetic.csv --model re --format md \
  --network-svg gallery/network_geometry_demo.svg \
  --forest-svg gallery/pscore_forest_demo.svg
nma-calc league data/network_nma_synthetic.csv --exp --format latex
nma-calc nodesplit data/network_nma_synthetic.csv --model re --format json
```

**方法学声明**：本仓库仅用于系统综述与生物统计方法学研究及教学；全部数据
均为 100% 合成示例（`synthetic_demo_only`），不含真实患者信息，不构成医疗
诊断、治疗建议或药物推荐，也不代表任何机构背书。

## Citing

```bibtex
@software{rex2026nma,
  author  = {Rex},
  title   = {clinical-network-meta-analysis-cli: zero-dependency frequentist
             graph-theoretical network meta-analysis},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/871922384/clinical-network-meta-analysis-cli}
}
```

Key references:

- Rücker G. Network meta-analysis, electrical networks and graph theory.
  *Research Synthesis Methods* 2012;3:312–324.
- Rücker G, Schwarzer G. Ranking treatments in frequentist network
  meta-analysis works without resampling methods. *BMC Medical Research
  Methodology* 2015;15:58.
- Bucher HC, Guyatt GH, Griffith LE, Walter SD. The results of direct and
  indirect treatment comparisons in meta-analysis of randomized controlled
  trials. *Journal of Clinical Epidemiology* 1997;50:683–691.

## License

MIT © 2026 Rex. See [LICENSE](LICENSE).

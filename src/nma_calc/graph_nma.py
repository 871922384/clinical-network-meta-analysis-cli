"""Frequentist graph-theoretical network meta-analysis (Rücker 2012).

The implementation follows the electrical-network formulation:

* every study contributes pairwise treatment contrasts,
* multi-arm studies have their edge variances adjusted by the exact
  Moore-Penrose pseudoinverse rule of Rücker (2012), so a k-arm trial is
  never counted as k(k-1)/2 independent trials,
* the network is fitted by weighted least squares on the graph Laplacian,
* heterogeneity is estimated with the generalised DerSimonian-Laird
  estimator, including the multi-arm correlation correction,
* P-scores and back-calculation node-splitting follow Rücker & Schwarzer
  (2015) and the netmeta SIDE method.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

from . import linalg
from .stats_math import chi2_sf, norm_cdf, norm_ppf, quantize

__all__ = [
    "NMAError",
    "Contrast",
    "StudyBlock",
    "Network",
    "FitResult",
    "NodeSplitRow",
    "load_network",
    "load_network_rows",
    "fit_network",
    "node_split",
    "bucher_indirect",
]

_LOGIT_EPS = 0.5


class NMAError(ValueError):
    """Raised for malformed data or an unusable evidence network."""


@dataclass(frozen=True)
class Contrast:
    study: str
    treat1: str
    treat2: str
    effect: float
    se: float
    n1: float | None = None
    n2: float | None = None


@dataclass
class StudyBlock:
    study: str
    arms: tuple[str, ...]
    contrasts: list[Contrast]  # canonical order: arms[i] vs arms[j], i < j
    variances: list[float] = field(default_factory=list)

    @property
    def k(self) -> int:
        return len(self.arms)

    @property
    def multi_arm(self) -> bool:
        return self.k > 2

    @property
    def design(self) -> tuple[str, ...]:
        return tuple(sorted(self.arms))

    @property
    def independent_df(self) -> int:
        return self.k - 1


@dataclass
class Network:
    treatments: list[str]
    blocks: list[StudyBlock]
    reference: str
    measure: str  # "OR" for arm-level binary data, "generic" otherwise
    n_by_treatment: dict[str, float]
    edge_studies: dict[tuple[str, str], list[str]]
    multi_arm_studies: list[str]

    @property
    def K(self) -> int:
        return len(self.treatments)

    @property
    def n_studies(self) -> int:
        return len(self.blocks)

    @property
    def n_comparisons(self) -> int:
        return sum(len(b.contrasts) for b in self.blocks)

    @property
    def designs(self) -> dict[tuple[str, ...], list[StudyBlock]]:
        out: dict[tuple[str, ...], list[StudyBlock]] = {}
        for block in self.blocks:
            out.setdefault(block.design, []).append(block)
        return out

    def index(self, treatment: str) -> int:
        return self.treatments.index(treatment)

    def pair_key(self, a: str, b: str) -> tuple[str, str]:
        return (a, b) if a <= b else (b, a)

    def neighbours(self) -> dict[str, set[str]]:
        adj = {t: set() for t in self.treatments}
        for a, b in self.edge_studies:
            adj[a].add(b)
            adj[b].add(a)
        return adj

    def components(self) -> list[list[str]]:
        adj = self.neighbours()
        seen: set[str] = set()
        comps: list[list[str]] = []
        for start in self.treatments:
            if start in seen:
                continue
            stack = [start]
            seen.add(start)
            comp: list[str] = []
            while stack:
                node = stack.pop()
                comp.append(node)
                for nxt in sorted(adj[node]):
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            comps.append(sorted(comp))
        return comps

    def connected(self, a: str, b: str, blocks: Sequence[StudyBlock] | None = None) -> bool:
        blocks = self.blocks if blocks is None else blocks
        adj = {t: set() for t in self.treatments}
        for block in blocks:
            for i in range(block.k):
                for j in range(i + 1, block.k):
                    u, v = block.arms[i], block.arms[j]
                    adj[u].add(v)
                    adj[v].add(u)
        seen = {a}
        stack = [a]
        while stack:
            node = stack.pop()
            if node == b:
                return True
            for nxt in adj[node]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return False

    def subset(self, blocks: Sequence[StudyBlock], reference: str | None = None) -> "Network":
        treatments = sorted({arm for b in blocks for arm in b.arms})
        if reference in treatments:
            ordered = [reference] + [t for t in treatments if t != reference]
        else:
            ordered = treatments
        n_by_treatment = {t: self.n_by_treatment.get(t, 0.0) for t in ordered}
        edges: dict[tuple[str, str], list[str]] = {}
        multi: list[str] = []
        for block in blocks:
            for i in range(block.k):
                for j in range(i + 1, block.k):
                    key = (block.arms[i], block.arms[j]) if block.arms[i] <= block.arms[j] else (block.arms[j], block.arms[i])
                    edges.setdefault(key, []).append(block.study)
            if block.multi_arm:
                multi.append(block.study)
        net = Network(
            treatments=ordered,
            blocks=list(blocks),
            reference=reference if reference in ordered else ordered[0],
            measure=self.measure,
            n_by_treatment=n_by_treatment,
            edge_studies=edges,
            multi_arm_studies=multi,
        )
        if len(treatments) > 1 and len(net.components()) > 1:
            raise NMAError(
                "Reduced network is disconnected: "
                + " | ".join(", ".join(c) for c in net.components())
            )
        return net


@dataclass
class NodeSplitRow:
    treat1: str
    treat2: str
    studies: int
    direct: float
    se_direct: float
    indirect: float
    se_indirect: float
    diff: float
    se_diff: float
    z: float
    p: float


@dataclass
class QPart:
    label: str
    Q: float
    df: int
    p: float
    I2: float


@dataclass
class FitResult:
    network: Network
    model: str
    small_values: str
    treatments: list[str]
    theta: dict[str, float]
    cov: linalg.Matrix
    Q: float
    df: int
    p_Q: float
    I2: float
    tau2: float
    Q_within: float
    df_within: int
    Q_between: float
    df_between: int
    p_within: float
    p_between: float
    I2_within: float
    I2_between: float
    pscores: dict[str, float]
    adjusted_variances: dict[str, list[float]]
    direct: dict[tuple[str, str], tuple[float, float, int]]
    weights: list[float]

    def se_diff(self, a: str, b: str) -> float:
        i, j = self.treatments.index(a), self.treatments.index(b)
        value = self.cov[i][i] + self.cov[j][j] - 2.0 * self.cov[i][j]
        return math.sqrt(max(value, 0.0))

    def estimate(self, a: str, b: str) -> tuple[float, float, float, float]:
        """Point estimate and 95% CI for a - b on the analysis (log) scale."""
        effect = self.theta[a] - self.theta[b]
        se = self.se_diff(a, b)
        z = norm_ppf(0.975)
        return effect, se, effect - z * se, effect + z * se

    def p_score_rows(self) -> list[tuple[int, str, float]]:
        rows = sorted(self.pscores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [(i + 1, name, value) for i, (name, value) in enumerate(rows)]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _normalise_columns(header: Sequence[str]) -> dict[str, str]:
    aliases = {
        "study": "study",
        "studlab": "study",
        "study_id": "study",
        "trial": "study",
        "treat1": "treat1",
        "treatment1": "treat1",
        "treat2": "treat2",
        "treatment2": "treat2",
        "treat": "treat",
        "treatment": "treat",
        "effect": "effect",
        "te": "effect",
        "yi": "effect",
        "log_effect": "effect",
        "se": "se",
        "sete": "se",
        "std_err": "se",
        "events": "events",
        "event": "events",
        "responders": "events",
        "n": "n",
        "total": "n",
        "n1": "n1",
        "n2": "n2",
    }
    out = {}
    for raw in header:
        key = raw.strip().lower().replace("-", "_").replace(" ", "_")
        if key in aliases:
            out[aliases[key]] = raw
    return out


def _read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    p = Path(path)
    if not p.exists():
        raise NMAError(f"input file not found: {p}")
    lines = [ln for ln in p.read_text(encoding="utf-8-sig").splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise NMAError("input file is empty")
    reader = csv.DictReader(lines)
    return [dict(row) for row in reader]


def _to_float(text: str, field_name: str, study: str) -> float:
    try:
        value = float(str(text).strip())
    except (TypeError, ValueError) as exc:
        raise NMAError(f"study {study!r}: {field_name} is not numeric: {text!r}") from exc
    if not math.isfinite(value):
        raise NMAError(f"study {study!r}: {field_name} is not finite")
    return value


def load_network(path: str | Path, reference: str | None = None) -> Network:
    rows = _read_csv_rows(path)
    return load_network_rows(rows, reference=reference)


def load_network_rows(rows: Sequence[dict[str, str]], reference: str | None = None) -> Network:
    if not rows:
        raise NMAError("no data rows")
    cols = _normalise_columns(list(rows[0].keys()))
    contrast_cols = {"study", "treat1", "treat2", "effect", "se"}
    arm_cols = {"study", "treat", "events", "n"}
    if contrast_cols <= set(cols):
        return _build_contrast_network(rows, cols, reference)
    if arm_cols <= set(cols):
        return _build_arm_network(rows, cols, reference)
    raise NMAError(
        "unrecognised CSV layout; expected either "
        "study,treat1,treat2,effect,se or study,treat,events,n"
    )


def _group_rows(rows: Sequence[dict[str, str]], cols: dict[str, str]) -> list[tuple[str, list[dict[str, str]]]]:
    groups: dict[str, list[dict[str, str]]] = {}
    order: list[str] = []
    for row in rows:
        study = str(row[cols["study"]]).strip()
        if not study:
            raise NMAError("empty study label")
        if study not in groups:
            groups[study] = []
            order.append(study)
        groups[study].append(row)
    return [(s, groups[s]) for s in order]


def _canonical_pairs(arms: Sequence[str]) -> list[tuple[int, int]]:
    return [(i, j) for i in range(len(arms)) for j in range(i + 1, len(arms))]


def _build_contrast_network(rows, cols, reference):
    blocks: list[StudyBlock] = []
    for study, group in _group_rows(rows, cols):
        arms = sorted({str(r[cols["treat1"]]).strip() for r in group} | {str(r[cols["treat2"]]).strip() for r in group})
        if any(not a for a in arms):
            raise NMAError(f"study {study!r}: empty treatment label")
        k = len(arms)
        pairs = _canonical_pairs(arms)
        if k == 1:
            raise NMAError(f"study {study!r}: only one treatment")
        if len(group) != len(pairs):
            raise NMAError(
                f"study {study!r}: a multi-arm study must list every pairwise comparison "
                f"({len(pairs)} rows for {k} arms), found {len(group)}"
            )
        by_pair: dict[tuple[str, str], Contrast] = {}
        for r in group:
            t1 = str(r[cols["treat1"]]).strip()
            t2 = str(r[cols["treat2"]]).strip()
            if t1 == t2:
                raise NMAError(f"study {study!r}: comparison {t1} vs {t2} has identical arms")
            effect = _to_float(r[cols["effect"]], "effect", study)
            se = _to_float(r[cols["se"]], "se", study)
            if se <= 0.0:
                raise NMAError(f"study {study!r}: standard error must be positive")
            key = (t1, t2) if t1 <= t2 else (t2, t1)
            if key in by_pair:
                raise NMAError(f"study {study!r}: duplicate comparison {t1} vs {t2}")
            sign = 1.0 if (t1, t2) == key else -1.0
            raw_n1 = _to_float(r[cols["n1"]], "n1", study) if "n1" in cols and r.get(cols["n1"], "") != "" else None
            raw_n2 = _to_float(r[cols["n2"]], "n2", study) if "n2" in cols and r.get(cols["n2"], "") != "" else None
            n1, n2 = (raw_n1, raw_n2) if sign > 0 else (raw_n2, raw_n1)
            by_pair[key] = Contrast(study, key[0], key[1], sign * effect, se, n1, n2)
        missing = [f"{arms[i]}-{arms[j]}" for i, j in pairs if (arms[i], arms[j]) not in by_pair]
        if missing:
            raise NMAError(f"study {study!r}: missing pairwise comparisons: {', '.join(missing)}")
        contrasts = [by_pair[(arms[i], arms[j])] for i, j in pairs]
        blocks.append(
            StudyBlock(study=study, arms=tuple(arms), contrasts=contrasts, variances=[c.se ** 2 for c in contrasts])
        )
    return _assemble_network(blocks, reference, measure="generic")


def _build_arm_network(rows, cols, reference):
    blocks: list[StudyBlock] = []
    for study, group in _group_rows(rows, cols):
        arm_rows: dict[str, tuple[float, float]] = {}
        for r in group:
            arm = str(r[cols["treat"]]).strip()
            if not arm:
                raise NMAError(f"study {study!r}: empty treatment label")
            if arm in arm_rows:
                raise NMAError(f"study {study!r}: duplicate arm {arm!r}")
            events = _to_float(r[cols["events"]], "events", study)
            n = _to_float(r[cols["n"]], "n", study)
            if n <= 0.0 or events < 0.0 or events > n:
                raise NMAError(f"study {study!r}, arm {arm!r}: require 0 <= events <= n and n > 0")
            arm_rows[arm] = (events, n)
        if len(arm_rows) < 2:
            raise NMAError(f"study {study!r}: at least two arms are required")
        arms = sorted(arm_rows)
        zero = any(ev == 0.0 or ev == n for ev, n in arm_rows.values())
        logits: dict[str, float] = {}
        variances: dict[str, float] = {}
        for arm in arms:
            events, n = arm_rows[arm]
            if zero:
                a = events + _LOGIT_EPS
                total = n + 2.0 * _LOGIT_EPS
            else:
                a = events
                total = n
            b = total - a
            if a <= 0.0 or b <= 0.0:
                raise NMAError(f"study {study!r}, arm {arm!r}: undefined log odds")
            logits[arm] = math.log(a / b)
            variances[arm] = 1.0 / a + 1.0 / b
        pairs = _canonical_pairs(arms)
        contrasts = [
            Contrast(
                study,
                arms[i],
                arms[j],
                logits[arms[i]] - logits[arms[j]],
                math.sqrt(variances[arms[i]] + variances[arms[j]]),
                arm_rows[arms[i]][1],
                arm_rows[arms[j]][1],
            )
            for i, j in pairs
        ]
        blocks.append(
            StudyBlock(study=study, arms=tuple(arms), contrasts=contrasts, variances=[c.se ** 2 for c in contrasts])
        )
    return _assemble_network(blocks, reference, measure="OR")


def _assemble_network(blocks: list[StudyBlock], reference: str | None, measure: str) -> Network:
    treatments = sorted({arm for b in blocks for arm in b.arms})
    if len(treatments) < 2:
        raise NMAError("at least two treatments are required")
    if reference is None:
        reference = "Placebo" if "Placebo" in treatments else treatments[0]
    if reference not in treatments:
        raise NMAError(f"reference treatment {reference!r} is not in the network")
    ordered = [reference] + [t for t in treatments if t != reference]
    n_by_treatment = {t: 0.0 for t in ordered}
    for block in blocks:
        for contrast in block.contrasts:
            if contrast.n1 is not None:
                n_by_treatment[contrast.treat1] += contrast.n1
            if contrast.n2 is not None:
                n_by_treatment[contrast.treat2] += contrast.n2
    edges: dict[tuple[str, str], list[str]] = {}
    multi: list[str] = []
    for block in blocks:
        for contrast in block.contrasts:
            key = (contrast.treat1, contrast.treat2) if contrast.treat1 <= contrast.treat2 else (contrast.treat2, contrast.treat1)
            edges.setdefault(key, []).append(block.study)
        if block.multi_arm:
            multi.append(block.study)
    net = Network(
        treatments=ordered,
        blocks=blocks,
        reference=reference,
        measure=measure,
        n_by_treatment=n_by_treatment,
        edge_studies=edges,
        multi_arm_studies=multi,
    )
    comps = net.components()
    if len(comps) > 1:
        detail = " | ".join("{" + ", ".join(c) + "}" for c in comps)
        raise NMAError(
            "evidence network is disconnected; every treatment must be connected "
            f"through direct comparisons. Components: {detail}"
        )
    return net


# ---------------------------------------------------------------------------
# Multi-arm adjustment and weighted least squares
# ---------------------------------------------------------------------------
def adjust_multiarm(variances: Sequence[float], k: int) -> list[float]:
    """Exact Rücker (2012) edge-variance adjustment for a k-arm study.

    The k(k-1)/2 pairwise variances are mapped to effective independent
    edge variances with a Moore-Penrose pseudoinverse, so the multi-arm
    trial contributes k-1 degrees of freedom, never k(k-1)/2.
    """
    m = len(variances)
    if k <= 2 or m <= 1:
        return list(variances)
    pairs = _canonical_pairs(tuple(range(k)))
    if m != len(pairs):
        raise NMAError("multi-arm variance vector does not match the number of arms")
    if any(v <= 0.0 for v in variances):
        raise NMAError("multi-arm variances must be positive")
    b = linalg.incidence(pairs, k)
    bt = linalg.transpose(b)
    weighted = linalg.matmul(bt, linalg.matmul(linalg.diag(variances), b))
    diag_vals = [weighted[i][i] for i in range(k)]
    r = [[(diag_vals[i] if i == j else 0.0) - weighted[i][j] for j in range(k)] for i in range(k)]
    bb = linalg.matmul(bt, b)
    lt = linalg.matmul(linalg.matmul(bb, r), bb)
    scale = -0.5 / (k * k)
    lt = [[scale * lt[i][j] for j in range(k)] for i in range(k)]
    l = linalg.pinv_symmetric(lt)
    w = [[(l[i][i] if i == j else 0.0) - l[i][j] for j in range(k)] for i in range(k)]
    adjusted = []
    for i, j in pairs:
        weight = w[i][j]
        if not math.isfinite(weight) or weight <= 0.0:
            raise NMAError("multi-arm adjustment produced a non-positive edge weight")
        adjusted.append(1.0 / weight)
    return adjusted


@dataclass
class _WLS:
    theta: linalg.Vector
    cov: linalg.Matrix
    laplacian: linalg.Matrix
    q: float
    weights: linalg.Vector


def _stack(net: Network, variances: Sequence[Sequence[float]]):
    x: linalg.Matrix = []
    y: linalg.Vector = []
    w: linalg.Vector = []
    block_slices: list[tuple[int, int, StudyBlock]] = []
    row = 0
    for block, vblock in zip(net.blocks, variances):
        start = row
        for contrast, variance in zip(block.contrasts, vblock):
            vec = [0.0] * net.K
            vec[net.index(contrast.treat1)] = 1.0
            vec[net.index(contrast.treat2)] = -1.0
            x.append(vec)
            y.append(contrast.effect)
            w.append(1.0 / variance)
            row += 1
        block_slices.append((start, row, block))
    return x, y, w, block_slices


def _wls(x, y, w, k) -> _WLS:
    xt = linalg.transpose(x)
    wx = [[w[r] * x[r][c] for c in range(k)] for r in range(len(x))]
    laplacian = linalg.matmul(xt, wx)
    rhs = linalg.matvec(xt, [w[r] * y[r] for r in range(len(y))])
    cov = linalg.pinv_symmetric(laplacian)
    theta = linalg.matvec(cov, rhs)
    q = max(0.0, sum(w[r] * y[r] * y[r] for r in range(len(y))) - linalg.dot(rhs, theta))
    return _WLS(theta=theta, cov=cov, laplacian=laplacian, q=q, weights=list(w))


def _tau2(net: Network, x, y, w, fit: _WLS, df: int) -> float:
    n = len(y)
    if df <= 0 or n == 0:
        return 0.0
    g = linalg.matmul(linalg.matmul(x, fit.cov), linalg.transpose(x))
    h = [[g[i][j] * w[j] for j in range(n)] for i in range(n)]
    xx = linalg.matmul(x, linalg.transpose(x))
    studies = [c.study for block in net.blocks for c in block.contrasts]
    omega = [[0.5 * xx[i][j] if studies[i] == studies[j] else 0.0 for j in range(n)] for i in range(n)]
    i_minus_h = [[(1.0 if i == j else 0.0) - h[i][j] for j in range(n)] for i in range(n)]
    denom = linalg.trace(linalg.matmul(i_minus_h, linalg.matmul(omega, linalg.diag(w))))
    if denom <= 0.0:
        return 0.0
    return max(0.0, (fit.q - df) / denom)


def _q_within(net: Network, x, y, w, block_slices) -> tuple[float, int]:
    total_q = 0.0
    total_df = 0
    for design, blocks in net.designs.items():
        rows = []
        block_names = {b.study for b in blocks}
        for start, end, block in block_slices:
            if block.study in block_names:
                rows.extend(range(start, end))
        xd = [x[r] for r in rows]
        yd = [y[r] for r in rows]
        wd = [w[r] for r in rows]
        k = net.K
        xt = linalg.transpose(xd)
        l = linalg.matmul(xt, [[wd[r] * xd[r][c] for c in range(k)] for r in range(len(xd))])
        rhs = linalg.matvec(xt, [wd[r] * yd[r] for r in range(len(yd))])
        theta = linalg.matvec(linalg.pinv_symmetric(l), rhs)
        resid = [yd[r] - sum(xd[r][c] * theta[c] for c in range(k)) for r in range(len(yd))]
        q = max(0.0, sum(wd[r] * resid[r] * resid[r] for r in range(len(yd))))
        df = sum(b.independent_df for b in blocks) - (len(design) - 1)
        total_q += q
        total_df += max(0, df)
    return total_q, total_df


def _p_scores(net: Network, theta: linalg.Vector, cov: linalg.Matrix, small_values: str) -> dict[str, float]:
    k = net.K
    scores: dict[str, float] = {}
    for i, name in enumerate(net.treatments):
        acc = 0.0
        for j in range(k):
            if i == j:
                continue
            var = cov[i][i] + cov[j][j] - 2.0 * cov[i][j]
            se = math.sqrt(max(var, 1e-300))
            if small_values == "good":
                z = (theta[j] - theta[i]) / se
            else:
                z = (theta[i] - theta[j]) / se
            acc += norm_cdf(z)
        scores[name] = acc / (k - 1)
    return scores


def _direct_estimates(net: Network) -> dict[tuple[str, str], tuple[float, float, int]]:
    out: dict[tuple[str, str], tuple[float, float, int]] = {}
    for block in net.blocks:
        for contrast in block.contrasts:
            key = net.pair_key(contrast.treat1, contrast.treat2)
            sign = 1.0 if contrast.treat1 == key[0] else -1.0
            effect = sign * contrast.effect
            se = contrast.se
            weight = 1.0 / (se * se)
            if key in out:
                old_effect, old_se, count = out[key]
                old_weight = 1.0 / (old_se * old_se)
                new_effect = (old_effect * old_weight + effect * weight) / (old_weight + weight)
                new_se = math.sqrt(1.0 / (old_weight + weight))
                out[key] = (new_effect, new_se, count + 1)
            else:
                out[key] = (effect, se, 1)
    return out


def _adjusted_variances(net: Network, extra: float = 0.0) -> list[list[float]]:
    out: list[list[float]] = []
    for block in net.blocks:
        base = [v + extra for v in block.variances]
        out.append(adjust_multiarm(base, block.k))
    return out


def fit_network(
    net: Network,
    model: str = "re",
    small_values: str = "good",
    reference: str | None = None,
) -> FitResult:
    if model not in {"fe", "re"}:
        raise NMAError("model must be 'fe' or 're'")
    if small_values not in {"good", "bad"}:
        raise NMAError("small-values must be 'good' or 'bad'")
    if reference is not None and reference != net.reference:
        net = _reorder_network(net, reference)

    v_fe = _adjusted_variances(net, 0.0)
    x, y, w, slices = _stack(net, v_fe)
    fe = _wls(x, y, w, net.K)
    df_total = sum(b.independent_df for b in net.blocks) - (net.K - 1)
    tau2 = _tau2(net, x, y, w, fe, df_total)

    # Heterogeneity is always evaluated under the common-effect weights.
    q = fe.q
    q_within, df_within = _q_within(net, x, y, w, slices)

    if model == "re":
        v_used = _adjusted_variances(net, tau2)
        x, y, w, slices = _stack(net, v_used)
        fit = _wls(x, y, w, net.K)
    else:
        v_used = v_fe
        fit = fe

    p_q = chi2_sf(q, df_total) if df_total > 0 else float("nan")
    i2 = max(0.0, (q - df_total) / q) if q > 0.0 and df_total > 0 else 0.0
    q_between = max(0.0, q - q_within)
    df_between = max(0, df_total - df_within)
    p_within = chi2_sf(q_within, df_within) if df_within > 0 else float("nan")
    p_between = chi2_sf(q_between, df_between) if df_between > 0 else float("nan")
    i2_within = max(0.0, (q_within - df_within) / q_within) if q_within > 0.0 and df_within > 0 else 0.0
    i2_between = max(0.0, (q_between - df_between) / q_between) if q_between > 0.0 and df_between > 0 else 0.0
    theta = {name: fit.theta[i] for i, name in enumerate(net.treatments)}
    pscores = _p_scores(net, fit.theta, fit.cov, small_values)
    adjusted = {block.study: v_used[i] for i, block in enumerate(net.blocks)}
    return FitResult(
        network=net,
        model=model,
        small_values=small_values,
        treatments=list(net.treatments),
        theta=theta,
        cov=fit.cov,
        Q=q,
        df=df_total,
        p_Q=p_q,
        I2=i2,
        tau2=tau2,
        Q_within=q_within,
        df_within=df_within,
        Q_between=q_between,
        df_between=df_between,
        p_within=p_within,
        p_between=p_between,
        I2_within=i2_within,
        I2_between=i2_between,
        pscores=pscores,
        adjusted_variances=adjusted,
        direct=_direct_estimates(net),
        weights=w,
    )


def _reorder_network(net: Network, reference: str) -> Network:
    if reference not in net.treatments:
        raise NMAError(f"reference treatment {reference!r} is not in the network")
    treatments = [reference] + [t for t in net.treatments if t != reference]
    return Network(
        treatments=treatments,
        blocks=net.blocks,
        reference=reference,
        measure=net.measure,
        n_by_treatment=dict(net.n_by_treatment),
        edge_studies=dict(net.edge_studies),
        multi_arm_studies=net.multi_arm_studies,
    )


# ---------------------------------------------------------------------------
# Bucher / node-splitting
# ---------------------------------------------------------------------------
def bucher_indirect(ab: tuple[float, float], ac: tuple[float, float], bc: tuple[float, float]) -> tuple[float, float]:
    """Classical Bucher indirect estimate for A-B from A-C and B-C."""
    effect = ac[0] - bc[0]
    se = math.sqrt(ac[1] ** 2 + bc[1] ** 2)
    return effect, se


def _direct_evidence(
    net: Network, a: str, b: str, tau2: float = 0.0
) -> tuple[float, float, int]:
    """Inverse-variance pool of the direct contrasts for one edge."""
    weighted_sum = 0.0
    total_weight = 0.0
    count = 0
    for block in net.blocks:
        for contrast in block.contrasts:
            if net.pair_key(contrast.treat1, contrast.treat2) != (a, b):
                continue
            effect = contrast.effect if contrast.treat1 == a else -contrast.effect
            weight = 1.0 / (contrast.se * contrast.se + tau2)
            weighted_sum += weight * effect
            total_weight += weight
            count += 1
    if total_weight <= 0.0:
        raise NMAError(f"no direct evidence for {a} vs {b}")
    return weighted_sum / total_weight, math.sqrt(1.0 / total_weight), count


def _direct_tau2(net: Network, a: str, b: str) -> float:
    rows = []
    for block in net.blocks:
        for contrast in block.contrasts:
            if net.pair_key(contrast.treat1, contrast.treat2) == (a, b):
                effect = contrast.effect if contrast.treat1 == a else -contrast.effect
                rows.append((effect, contrast.se))
    if len(rows) < 2:
        return 0.0
    w = [1.0 / se ** 2 for _, se in rows]
    pooled = sum(wi * yi for wi, (yi, _) in zip(w, rows)) / sum(w)
    q = sum(wi * (yi - pooled) ** 2 for wi, (yi, _) in zip(w, rows))
    denom = sum(w) - sum(wi ** 2 for wi in w) / sum(w)
    if denom <= 0.0:
        return 0.0
    return max(0.0, (q - (len(rows) - 1)) / denom)


def node_split(net: Network, model: str = "re", reference: str | None = None) -> list[NodeSplitRow]:
    """Back-calculation node-splitting (netmeta SIDE method).

    For every edge with both direct and indirect evidence, the direct
    estimate is pooled from the direct contrasts and the indirect estimate
    is recovered from the network estimate and the direct evidence
    proportion:  indirect = (network - P * direct) / (1 - P), with
    P = Var(network) / Var(direct) and SE(indirect) = SE(network)/sqrt(1-P).
    """
    if reference is not None and reference != net.reference:
        net = _reorder_network(net, reference)
    fit = fit_network(net, model=model, small_values="good")
    rows: list[NodeSplitRow] = []
    for (a, b), (_, _, _count) in sorted(fit.direct.items()):
        tau_direct = _direct_tau2(net, a, b) if model == "re" else 0.0
        direct_effect, direct_se, count = _direct_evidence(net, a, b, tau_direct)
        overall_effect, overall_se, _, _ = fit.estimate(a, b)
        proportion = (overall_se * overall_se) / (direct_se * direct_se)
        if not math.isfinite(proportion) or proportion <= 1e-10 or proportion >= 1.0 - 1e-10:
            continue
        indirect_effect = (overall_effect - proportion * direct_effect) / (1.0 - proportion)
        indirect_se = overall_se / math.sqrt(1.0 - proportion)
        diff = direct_effect - indirect_effect
        se_diff = math.sqrt(direct_se * direct_se + indirect_se * indirect_se)
        z = diff / se_diff if se_diff > 0.0 else 0.0
        p = 2.0 * norm_cdf(-abs(z))
        rows.append(
            NodeSplitRow(
                treat1=a,
                treat2=b,
                studies=count,
                direct=direct_effect,
                se_direct=direct_se,
                indirect=indirect_effect,
                se_indirect=indirect_se,
                diff=diff,
                se_diff=se_diff,
                z=z,
                p=p,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------
def estimate_payload(fit: FitResult, a: str, b: str) -> dict:
    effect, se, low, high = fit.estimate(a, b)
    payload = {
        "treat1": a,
        "treat2": b,
        "log_effect": quantize(effect),
        "se": quantize(se),
        "log_ci_low": quantize(low),
        "log_ci_high": quantize(high),
    }
    if fit.network.measure == "OR":
        payload["effect"] = quantize(math.exp(effect))
        payload["ci_low"] = quantize(math.exp(low))
        payload["ci_high"] = quantize(math.exp(high))
    else:
        payload["effect"] = quantize(effect)
        payload["ci_low"] = quantize(low)
        payload["ci_high"] = quantize(high)
    return payload


def fit_payload(fit: FitResult) -> dict:
    net = fit.network
    pairs = []
    for i, a in enumerate(fit.treatments):
        for j in range(i + 1, len(fit.treatments)):
            b = fit.treatments[j]
            payload = estimate_payload(fit, a, b)
            direct = fit.direct.get(net.pair_key(a, b))
            if direct is not None:
                de, dse, dk = direct
                if net.pair_key(a, b)[0] != a:
                    de = -de
                payload["direct_log_effect"] = quantize(de)
                payload["direct_se"] = quantize(dse)
                payload["direct_studies"] = dk
            pairs.append(payload)
    return {
        "schema": "nma-calc/v1",
        "synthetic_demo_only": True,
        "measure": net.measure,
        "model": fit.model,
        "small_values": fit.small_values,
        "reference": net.reference,
        "network": {
            "treatments": net.treatments,
            "studies": net.n_studies,
            "comparisons": net.n_comparisons,
            "edges": len(net.edge_studies),
            "multi_arm_studies": net.multi_arm_studies,
            "designs": [" + ".join(d) for d in sorted(net.designs)],
        },
        "tau2": quantize(fit.tau2),
        "heterogeneity": {
            "Q_total": quantize(fit.Q),
            "df_total": fit.df,
            "p_total": quantize(fit.p_Q),
            "I2_total": quantize(100.0 * fit.I2),
            "Q_within": quantize(fit.Q_within),
            "df_within": fit.df_within,
            "p_within": quantize(fit.p_within),
            "I2_within": quantize(100.0 * fit.I2_within),
            "Q_between": quantize(fit.Q_between),
            "df_between": fit.df_between,
            "p_between": quantize(fit.p_between),
            "I2_between": quantize(100.0 * fit.I2_between),
        },
        "estimates": pairs,
        "pscores": {k: quantize(v) for k, v in fit.pscores.items()},
        "theta": {k: quantize(v) for k, v in fit.theta.items()},
    }


def league_payload(fit: FitResult, show_direct: bool = False) -> dict:
    net = fit.network
    matrix = []
    for i, a in enumerate(fit.treatments):
        row = []
        for j, b in enumerate(fit.treatments):
            if i == j:
                row.append({"kind": "name", "name": a})
            elif i > j:
                row.append({"kind": "nma", **estimate_payload(fit, a, b)})
            else:
                direct = fit.direct.get(net.pair_key(a, b))
                if show_direct and direct is not None:
                    de, dse, dk = direct
                    if net.pair_key(a, b)[0] != a:
                        de = -de
                    z = norm_ppf(0.975)
                    item = {
                        "kind": "direct",
                        "treat1": a,
                        "treat2": b,
                        "log_effect": quantize(de),
                        "se": quantize(dse),
                        "log_ci_low": quantize(de - z * dse),
                        "log_ci_high": quantize(de + z * dse),
                        "studies": dk,
                    }
                    if net.measure == "OR":
                        item["effect"] = quantize(math.exp(de))
                        item["ci_low"] = quantize(math.exp(de - z * dse))
                        item["ci_high"] = quantize(math.exp(de + z * dse))
                    else:
                        item["effect"] = quantize(de)
                        item["ci_low"] = quantize(de - z * dse)
                        item["ci_high"] = quantize(de + z * dse)
                    row.append(item)
                else:
                    row.append({"kind": "empty"})
        matrix.append(row)
    return {
        "schema": "nma-calc/league/v1",
        "measure": net.measure,
        "reference": net.reference,
        "treatments": list(fit.treatments),
        "matrix": matrix,
    }

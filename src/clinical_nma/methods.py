"""Zero-hallucination methods paragraph generator for PRISMA-NMA manuscripts.

Every number in the generated text is read from a :class:`FitResult`; the
generator never invents study details, effect directions, clinical
interpretations or citations beyond the two methodological references that
define the algorithms implemented here.
"""

from __future__ import annotations

from .graph_nma import FitResult, NodeSplitRow
from .stats_math import fmt, fmt_p

__all__ = ["methods_paragraph", "method_references", "METHOD_REFERENCES"]

METHOD_REFERENCES = (
    "Rücker G. Network meta-analysis, electrical networks and graph theory. "
    "Res Synth Methods. 2012;3(4):312-324. doi:10.1002/jrsm.1058.",
    "Rücker G, Schwarzer G. Ranking treatments in frequentist network meta-analysis "
    "works without resampling methods. BMC Med Res Methodol. 2015;15:58. "
    "doi:10.1186/s12874-015-0060-8.",
)


def method_references() -> str:
    return "\n".join(f"{i}. {ref}" for i, ref in enumerate(METHOD_REFERENCES, start=1))


def methods_paragraph(
    fit: FitResult,
    *,
    software: str = "clinical-nma",
    version: str | None = None,
    nodesplit: list[NodeSplitRow] | None = None,
    data_note: str | None = None,
) -> str:
    """Return a publication-ready methods paragraph built only from ``fit``."""
    net = fit.network
    model_text = "random-effects" if fit.model == "re" else "common-effect (fixed-effect)"
    designs = sorted(net.designs)
    n_multi = len(net.multi_arm_studies)
    multi = (
        f"{n_multi} multi-arm trial"
        + ("" if n_multi == 1 else "s")
        + (" was " if n_multi == 1 else " were ")
        + "down-weighted with the Moore-Penrose pseudoinverse adjustment"
        if n_multi
        else "no multi-arm trials required a variance adjustment"
    )
    name = f"{software} {version}".strip() if version else software
    best_rank, best_name, best_score = fit.p_score_rows()[0]

    parts = [
        f"A frequentist, graph-theoretical network meta-analysis was performed with {name} "
        f"using the electrical-network formulation of Rücker (2012).",
        f"The evidence network comprised {net.K} treatments, {net.n_studies} studies, "
        f"{net.n_comparisons} pairwise comparisons and {len(designs)} treatment-set "
        f"design{'s' if len(designs) != 1 else ''} ({'; '.join(' + '.join(d) for d in designs)}); "
        f"{multi}.",
        f"A {model_text} model was fitted on the {net.measure_info.label} ({net.measure}) scale "
        f"with {net.reference} as the reference treatment.",
        f"Heterogeneity was estimated with the generalised DerSimonian-Laird method of moments "
        f"(τ² = {fmt(fit.tau2, 6)}).",
        f"Total heterogeneity was Q = {fmt(fit.Q, 3)} on {fit.df} degrees of freedom "
        f"(p = {fmt_p(fit.p_Q)}; I² = {fmt(100.0 * fit.I2, 1)}%).",
        f"Within-design heterogeneity was Q = {fmt(fit.Q_within, 3)} on {fit.df_within} degrees "
        f"of freedom (p = {fmt_p(fit.p_within)}; I² = {fmt(100.0 * fit.I2_within, 1)}%), and "
        f"between-design inconsistency was Q = {fmt(fit.Q_between, 3)} on {fit.df_between} degrees "
        f"of freedom (p = {fmt_p(fit.p_between)}; I² = {fmt(100.0 * fit.I2_between, 1)}%).",
        f"Treatment ranking used P-scores (Rücker & Schwarzer, 2015), the frequentist analogue of "
        f"SUCRA; {best_name} had the highest P-score ({fmt(best_score, 4)} of a possible 1).",
    ]
    if nodesplit is not None:
        if nodesplit:
            min_p = min(row.p for row in nodesplit)
            significant = sum(1 for row in nodesplit if row.p < 0.05)
            parts.append(
                f"Direct and indirect evidence was compared for {len(nodesplit)} comparisons "
                f"using back-calculation node-splitting; the smallest disagreement p-value was "
                f"{fmt_p(min_p)} and {significant} comparison"
                f"{'' if significant == 1 else 's'} reached p < 0.05."
            )
        else:
            parts.append(
                "Node-splitting was not applicable because no comparison had both direct and "
                "indirect evidence."
            )
    if data_note:
        parts.append(data_note.rstrip(".") + ".")
    return " ".join(parts)

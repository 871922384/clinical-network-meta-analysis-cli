"""Effect-size conversion for arm-level and contrast-level NMA input.

The module is deliberately small and explicit.  Every formula below is the
standard inverse-variance formula used by R's ``meta``/``netmeta`` packages:

* binary data: log odds ratio (``OR``), log risk ratio (``RR``) and risk
  difference (``RD``) with the 0.5 continuity correction for OR/RR,
* continuous data: mean difference (``MD``) and Hedges' ``g`` standardised
  mean difference (``SMD``).

All effects are oriented as ``treat1 - treat2`` on the analysis scale.  For
OR and RR that scale is logarithmic; :data:`MEASURES` records whether a
back-transformation is needed before display.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "Measure",
    "MEASURES",
    "NMAEffectError",
    "resolve_measure",
    "binary_pair",
    "continuous_pair",
    "hedges_g",
    "hedges_g_multiarm",
    "back_transform",
]


class NMAEffectError(ValueError):
    """Raised when arm-level data cannot yield a valid effect size."""


@dataclass(frozen=True)
class Measure:
    code: str
    label: str
    log_scale: bool
    family: str  # "binary", "continuous" or "generic"
    digits: int = 2


MEASURES: dict[str, Measure] = {
    "OR": Measure("OR", "odds ratio", True, "binary", 2),
    "RR": Measure("RR", "risk ratio", True, "binary", 2),
    "RD": Measure("RD", "risk difference", False, "binary", 3),
    "MD": Measure("MD", "mean difference", False, "continuous", 2),
    "SMD": Measure("SMD", "standardised mean difference (Hedges' g)", False, "continuous", 2),
    "GEN": Measure("GEN", "generic effect", False, "generic", 3),
}

_ALIASES = {
    "": "GEN",
    "GENERIC": "GEN",
    "LOGOR": "OR",
    "LOG_OR": "OR",
    "LOGRR": "RR",
    "LOG_RR": "RR",
    "RISKDIFFERENCE": "RD",
    "RISK_DIFFERENCE": "RD",
    "MEANDIFFERENCE": "MD",
    "MEAN_DIFFERENCE": "MD",
    "HEDGESG": "SMD",
    "HEDGES_G": "SMD",
}


def resolve_measure(name: str | None, family: str) -> str:
    """Validate a measure name against the layout that produced the data."""
    if name is None:
        return {"binary": "OR", "continuous": "MD", "generic": "GEN"}[family]
    code = str(name).strip().upper().replace(" ", "_")
    code = _ALIASES.get(code, code)
    if code not in MEASURES:
        raise NMAEffectError(f"unknown effect measure {name!r}; choose from {', '.join(MEASURES)}")
    measure = MEASURES[code]
    if family != "generic" and measure.family != family:
        raise NMAEffectError(
            f"effect measure {code} is not compatible with {family} arm-level data"
        )
    return code


def back_transform(code: str, value: float) -> float:
    """Map an analysis-scale value to the reporting scale."""
    return math.exp(value) if MEASURES[code].log_scale else value


def _check_binary(events: float, n: float, arm: str) -> None:
    if not (math.isfinite(events) and math.isfinite(n)):
        raise NMAEffectError(f"arm {arm!r}: events and n must be finite")
    if n <= 0.0:
        raise NMAEffectError(f"arm {arm!r}: n must be positive")
    if events < 0.0 or events > n:
        raise NMAEffectError(f"arm {arm!r}: require 0 <= events <= n")


def binary_pair(
    event1: float,
    n1: float,
    event2: float,
    n2: float,
    measure: str,
    correct: bool = True,
    arm1: str = "treat1",
    arm2: str = "treat2",
) -> tuple[float, float]:
    """Return ``(effect, se)`` for a binary comparison.

    ``effect`` is ``log(OR)``, ``log(RR)`` or ``RD`` depending on ``measure``.
    With ``correct=True`` and a zero cell in either arm, 0.5 is added to every
    cell of the 2x2 table (the usual meta-analysis continuity correction).
    """
    _check_binary(event1, n1, arm1)
    _check_binary(event2, n2, arm2)
    if measure not in {"OR", "RR", "RD"}:
        raise NMAEffectError(f"{measure!r} is not a binary effect measure")

    zero = event1 <= 0.0 or event1 >= n1 or event2 <= 0.0 or event2 >= n2
    if measure in {"OR", "RR"} and correct and zero:
        a, b = event1 + 0.5, (n1 - event1) + 0.5
        c, d = event2 + 0.5, (n2 - event2) + 0.5
    else:
        a, b = event1, n1 - event1
        c, d = event2, n2 - event2

    if measure == "OR":
        if min(a, b, c, d) <= 0.0:
            raise NMAEffectError("log odds ratio is undefined with a zero cell and no correction")
        effect = math.log((a / b) / (c / d))
        variance = 1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d
    elif measure == "RR":
        total1, total2 = a + b, c + d
        if a <= 0.0 or c <= 0.0:
            raise NMAEffectError("log risk ratio is undefined with a zero cell and no correction")
        effect = math.log((a / total1) / (c / total2))
        variance = 1.0 / a - 1.0 / total1 + 1.0 / c - 1.0 / total2
    else:  # RD uses the uncorrected risks
        p1 = event1 / n1
        p2 = event2 / n2
        effect = p1 - p2
        variance = p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2

    if not math.isfinite(effect) or not math.isfinite(variance) or variance <= 0.0:
        raise NMAEffectError("comparison produced a non-finite or non-positive variance")
    return effect, math.sqrt(variance)


def hedges_g(
    mean1: float,
    sd1: float,
    n1: float,
    mean2: float,
    sd2: float,
    n2: float,
    arm1: str = "treat1",
    arm2: str = "treat2",
) -> tuple[float, float]:
    """Hedges' g and its variance for two independent groups.

    Uses the exact small-sample factor
    ``J(df) = Gamma(df/2) / (sqrt(df/2) Gamma((df-1)/2))`` and the exact
    variance factor ``K(df) = 1 - (df - 2) / (df J(df)^2)`` with
    ``df = n1 + n2 - 2``.  This is the ``exact.smd = TRUE`` convention of
    R ``meta``/``netmeta``, so the values agree to machine precision.
    """
    for label, sd, n in ((arm1, sd1, n1), (arm2, sd2, n2)):
        if not (math.isfinite(sd) and math.isfinite(n)):
            raise NMAEffectError(f"arm {label!r}: sd and n must be finite")
        if sd < 0.0 or n <= 0.0:
            raise NMAEffectError(f"arm {label!r}: require sd >= 0 and n > 0")
    df = n1 + n2 - 2.0
    if df <= 2.0:
        raise NMAEffectError("Hedges' g requires n1 + n2 > 4")
    pooled_var = ((n1 - 1.0) * sd1 * sd1 + (n2 - 1.0) * sd2 * sd2) / df
    if pooled_var <= 0.0:
        raise NMAEffectError("Hedges' g requires a positive pooled standard deviation")
    d = (mean1 - mean2) / math.sqrt(pooled_var)
    j = math.exp(math.lgamma(df / 2.0) - 0.5 * math.log(df / 2.0) - math.lgamma((df - 1.0) / 2.0))
    k = 1.0 - (df - 2.0) / (df * j * j)
    g = j * d
    variance = 1.0 / n1 + 1.0 / n2 + g * g * k
    if not math.isfinite(variance) or variance <= 0.0:
        raise NMAEffectError("Hedges' g produced a non-positive variance")
    return g, math.sqrt(variance)


def hedges_g_multiarm(
    mean1: float,
    mean2: float,
    n1: float,
    n2: float,
    pooled_sd: float,
    df: float,
) -> tuple[float, float]:
    """Hedges' g for a pair inside a multi-arm study.

    The pooled standard deviation and the degrees of freedom are computed once
    from all arms of the study (``df = sum(n) - k``), which keeps the
    standardised effects of a multi-arm trial on one common scale.
    """
    if pooled_sd <= 0.0 or not math.isfinite(pooled_sd):
        raise NMAEffectError("multi-arm SMD requires a positive pooled standard deviation")
    if df <= 2.0:
        raise NMAEffectError("multi-arm SMD requires more than two residual degrees of freedom")
    d = (mean1 - mean2) / pooled_sd
    j = math.exp(math.lgamma(df / 2.0) - 0.5 * math.log(df / 2.0) - math.lgamma((df - 1.0) / 2.0))
    k = 1.0 - (df - 2.0) / (df * j * j)
    g = j * d
    variance = 1.0 / n1 + 1.0 / n2 + g * g * k
    if not math.isfinite(variance) or variance <= 0.0:
        raise NMAEffectError("multi-arm SMD produced a non-positive variance")
    return g, math.sqrt(variance)


def continuous_pair(
    mean1: float,
    sd1: float,
    n1: float,
    mean2: float,
    sd2: float,
    n2: float,
    measure: str,
    arm1: str = "treat1",
    arm2: str = "treat2",
) -> tuple[float, float]:
    """Return ``(effect, se)`` for a continuous comparison (MD or SMD)."""
    if measure == "SMD":
        return hedges_g(mean1, sd1, n1, mean2, sd2, n2, arm1, arm2)
    if measure != "MD":
        raise NMAEffectError(f"{measure!r} is not a continuous effect measure")
    for label, mean, sd, n in (
        (arm1, mean1, sd1, n1),
        (arm2, mean2, sd2, n2),
    ):
        if not all(math.isfinite(v) for v in (mean, sd, n)):
            raise NMAEffectError(f"arm {label!r}: mean, sd and n must be finite")
        if sd < 0.0 or n <= 0.0:
            raise NMAEffectError(f"arm {label!r}: require sd >= 0 and n > 0")
    variance = sd1 * sd1 / n1 + sd2 * sd2 / n2
    if variance <= 0.0:
        raise NMAEffectError("mean difference requires a positive variance")
    return mean1 - mean2, math.sqrt(variance)

"""Publication-grade vector SVG graphics with byte-deterministic output.

Three figures are provided:

* ``network_geometry_svg`` — circular network geometry plot; node area is
  proportional to the total sample size, edge width to the number of direct
  studies, and multi-arm comparisons are highlighted.
* ``forest_svg`` — NMA forest plot against the reference ordered by P-score,
  with a P-score bar panel on the right.
* ``rankogram_svg`` — P-score bar chart (rankogram analogue) with rank labels.

No timestamps, random ids or platform-dependent unrounded floats are written.
Every coordinate is snapped to six decimals before the final two-decimal
formatting, so two renders of the same data are byte-identical on x86_64 and
ARM64.
"""

from __future__ import annotations

import math
from pathlib import Path
from xml.sax.saxutils import escape

from .effects import back_transform
from .graph_nma import FitResult, Network

__all__ = [
    "network_geometry_svg",
    "forest_svg",
    "pscore_forest_svg",
    "rankogram_svg",
    "write_svg",
]

_FONT = "Helvetica, Arial, sans-serif"

# Rounded unit-circle coordinates keep the gallery identical on every platform.
_CIRCLE = {
    3: ((0.0, -1.0), (0.86603, 0.5), (-0.86603, 0.5)),
    4: ((0.0, -1.0), (1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)),
    5: ((0.0, -1.0), (0.95106, -0.30902), (0.58779, 0.80902), (-0.58779, 0.80902), (-0.95106, -0.30902)),
    6: ((0.0, -1.0), (0.86603, -0.5), (0.86603, 0.5), (0.0, 1.0), (-0.86603, 0.5), (-0.86603, -0.5)),
    7: ((0.0, -1.0), (0.78183, -0.62349), (0.97493, 0.22252), (0.43388, 0.90097), (-0.43388, 0.90097), (-0.97493, 0.22252), (-0.78183, -0.62349)),
    8: ((0.0, -1.0), (0.70711, -0.70711), (1.0, 0.0), (0.70711, 0.70711), (0.0, 1.0), (-0.70711, 0.70711), (-1.0, 0.0), (-0.70711, -0.70711)),
}


def _snap(value: float, decimals: int = 6) -> float:
    """Snap a coordinate to a fixed grid before final formatting."""
    if not math.isfinite(value):
        return 0.0
    return round(value, decimals)


def _num(value: float, digits: int = 2) -> str:
    text = f"{_snap(value):.{digits}f}"
    if text.startswith("-") and float(text) == 0.0:
        return text[1:]
    return text


def _positions(k: int, cx: float, cy: float, radius: float):
    if k in _CIRCLE:
        unit = _CIRCLE[k]
    else:
        unit = tuple(
            (
                math.cos(-math.pi / 2 + 2 * math.pi * i / k),
                math.sin(-math.pi / 2 + 2 * math.pi * i / k),
            )
            for i in range(k)
        )
    return [(cx + radius * ux, cy + radius * uy, ux, uy) for ux, uy in unit]


def _svg_header(width: int, height: int) -> list[str]:
    return [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
    ]


def network_geometry_svg(net: Network) -> str:
    width, height = 940, 680
    cx, cy, radius = 330.0, 380.0, 178.0
    pos = _positions(net.K, cx, cy, radius)

    counts = {key: len(v) for key, v in net.edge_studies.items()}
    max_count = max(counts.values()) if counts else 1
    totals = [max(net.n_by_treatment.get(t, 0.0), 0.0) for t in net.treatments]
    max_total = max(totals) if totals and max(totals) > 0 else 0.0
    multi_edges = set()
    for block in net.blocks:
        if not block.multi_arm:
            continue
        for i in range(block.k):
            for j in range(i + 1, block.k):
                multi_edges.add(tuple(sorted((block.arms[i], block.arms[j]))))

    out = _svg_header(width, height)
    out.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>')
    out.append(
        f'<text x="40" y="46" font-family="{_FONT}" font-size="22" font-weight="700" fill="#14213d">'
        "Network geometry (synthetic demo)</text>"
    )
    out.append(
        f'<text x="40" y="70" font-family="{_FONT}" font-size="12.5" fill="#4a5568">'
        "Node area ∝ total sample size · edge width ∝ number of direct studies · dashed edge = multi-arm trial</text>"
    )

    for (a, b), studies in sorted(counts.items()):
        ia, ib = net.treatments.index(a), net.treatments.index(b)
        x1, y1, _, _ = pos[ia]
        x2, y2, _, _ = pos[ib]
        weight = counts[(a, b)]
        stroke = 1.5 + 5.2 * weight / max_count
        multi = (a, b) in multi_edges or (b, a) in multi_edges
        dash = ' stroke-dasharray="8 6"' if multi else ""
        colour = "#b56576" if multi else "#8d99ae"
        out.append(
            f'<line x1="{_num(x1)}" y1="{_num(y1)}" x2="{_num(x2)}" y2="{_num(y2)}" '
            f'stroke="{colour}" stroke-width="{_num(stroke)}" stroke-linecap="round"{dash}/>'
        )
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy) or 1.0
        t = 0.40 if net.reference in (a, b) else 0.50
        mx, my = x1 + t * dx, y1 + t * dy
        side = 1.0 if net.treatments.index(a) < net.treatments.index(b) else -1.0
        ox, oy = -dy / length * 11.0 * side, dx / length * 11.0 * side
        label = f"k={weight}"
        lx, ly = mx + ox, my + oy
        wlabel = 6.4 * len(label) + 7.0
        out.append(
            f'<rect x="{_num(lx - wlabel / 2)}" y="{_num(ly - 11)}" width="{_num(wlabel)}" height="15" rx="2" '
            'fill="#ffffff" fill-opacity="0.88"/>'
        )
        out.append(
            f'<text x="{_num(lx)}" y="{_num(ly + 1)}" font-family="{_FONT}" font-size="11.5" '
            f'fill="#33415c" text-anchor="middle">{label}</text>'
        )

    for i, name in enumerate(net.treatments):
        x, y, ux, uy = pos[i]
        total = totals[i]
        r = 12.0 + 34.0 * math.sqrt(total / max_total) if max_total > 0 else 22.0
        fill = "#2a6f97" if name == net.reference else "#e9c46a"
        out.append(
            f'<circle cx="{_num(x)}" cy="{_num(y)}" r="{_num(r)}" fill="{fill}" stroke="#14213d" stroke-width="1.6"/>'
        )
        lx, ly = cx + ux * (radius + r + 20.0), cy + uy * (radius + r + 20.0)
        anchor = "middle" if abs(ux) < 0.2 else ("start" if ux > 0 else "end")
        out.append(
            f'<text x="{_num(lx)}" y="{_num(ly + 4)}" font-family="{_FONT}" font-size="13" font-weight="600" '
            f'fill="#14213d" text-anchor="{anchor}">{escape(name)}</text>'
        )
        if max_total > 0:
            out.append(
                f'<text x="{_num(lx)}" y="{_num(ly + 19)}" font-family="{_FONT}" font-size="10.5" '
                f'fill="#6b7280" text-anchor="{anchor}">n={int(round(total))}</text>'
            )

    legend_x, legend_y = 668.0, 145.0
    out.append(
        f'<rect x="{legend_x}" y="{legend_y}" width="240" height="210" rx="8" fill="#f8f9fa" stroke="#d7dce5"/>'
    )
    out.append(
        f'<text x="{legend_x + 16}" y="{legend_y + 28}" font-family="{_FONT}" font-size="13" font-weight="700" fill="#14213d">Legend</text>'
    )
    out.append(
        f'<circle cx="{legend_x + 28}" cy="{legend_y + 56}" r="12" fill="#2a6f97" stroke="#14213d" stroke-width="1.2"/>'
    )
    out.append(
        f'<text x="{legend_x + 50}" y="{legend_y + 60}" font-family="{_FONT}" font-size="11.5" fill="#33415c">reference treatment</text>'
    )
    out.append(
        f'<circle cx="{legend_x + 28}" cy="{legend_y + 86}" r="12" fill="#e9c46a" stroke="#14213d" stroke-width="1.2"/>'
    )
    out.append(
        f'<text x="{legend_x + 50}" y="{legend_y + 90}" font-family="{_FONT}" font-size="11.5" fill="#33415c">comparator treatment</text>'
    )
    out.append(
        f'<line x1="{legend_x + 16}" y1="{legend_y + 117}" x2="{legend_x + 44}" y2="{legend_y + 117}" stroke="#8d99ae" stroke-width="2"/>'
    )
    out.append(
        f'<text x="{legend_x + 54}" y="{legend_y + 121}" font-family="{_FONT}" font-size="11.5" fill="#33415c">2-arm direct evidence</text>'
    )
    out.append(
        f'<line x1="{legend_x + 16}" y1="{legend_y + 143}" x2="{legend_x + 44}" y2="{legend_y + 143}" stroke="#8d99ae" stroke-width="2" stroke-dasharray="8 6"/>'
    )
    out.append(
        f'<text x="{legend_x + 54}" y="{legend_y + 147}" font-family="{_FONT}" font-size="11.5" fill="#33415c">edge in a multi-arm trial</text>'
    )
    out.append(
        f'<text x="{legend_x + 16}" y="{legend_y + 176}" font-family="{_FONT}" font-size="11" fill="#6b7280">'
        f"{net.n_studies} studies · {net.n_comparisons} comparisons</text>"
    )
    out.append(
        f'<text x="{legend_x + 16}" y="{legend_y + 194}" font-family="{_FONT}" font-size="11" fill="#6b7280">'
        f"multi-arm: {escape(', '.join(net.multi_arm_studies)) if net.multi_arm_studies else 'none'}</text>"
    )

    out.append(
        f'<text x="40" y="654" font-family="{_FONT}" font-size="10.5" fill="#8a94a6">'
        "Synthetic teaching data only — no real patients or clinical recommendations.</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _log_ticks(low: float, high: float) -> list[float]:
    candidates = [0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0]
    ticks = [v for v in candidates if low <= v <= high]
    if 1.0 not in ticks and low <= 1.0 <= high:
        ticks.append(1.0)
    return sorted(set(ticks))


def forest_svg(fit: FitResult) -> str:
    width, height = 1040, 460
    net = fit.network
    reference = net.reference
    log_scale = net.measure_info.log_scale
    order = [name for _, name, _ in fit.p_score_rows() if name != reference]
    order.append(reference)

    values = []
    for name in order:
        if name == reference:
            values.append((name, 0.0, 0.0, 0.0, 0.0))
        else:
            effect, se, low, high = fit.estimate(name, reference)
            if log_scale:
                values.append(
                    (
                        name,
                        back_transform(net.measure, effect),
                        back_transform(net.measure, low),
                        back_transform(net.measure, high),
                        se,
                    )
                )
            else:
                values.append((name, effect, low, high, se))

    if log_scale:
        lows = [v[2] for v in values if v[0] != reference]
        highs = [v[3] for v in values if v[0] != reference]
        low = max(0.05, min(lows) * 0.85) if lows else 0.2
        high = max(highs) * 1.18 if highs else 5.0
        scale = math.log
        ticks = [v for v in (0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0) if low <= v <= high]
        if 1.0 not in ticks and low <= 1.0 <= high:
            ticks.append(1.0)
        ticks = sorted(set(ticks))
        axis_title = f"{net.measure} (log scale)"
    else:
        lows = [v[2] for v in values if v[0] != reference]
        highs = [v[3] for v in values if v[0] != reference]
        low = min(lows) * 1.15 if lows else -1.0
        high = max(highs) * 1.15 if highs else 1.0
        scale = float
        ticks = [low + (high - low) * i / 4 for i in range(5)]
        axis_title = f"{net.measure} (linear scale)"

    left, right = 300.0, 660.0
    lo_s, hi_s = scale(low), scale(high)

    def x_of(value: float) -> float:
        if hi_s == lo_s:
            return (left + right) / 2.0
        return left + (scale(value) - lo_s) / (hi_s - lo_s) * (right - left)

    max_se = max((v[4] for v in values if v[4] > 0), default=1.0)

    out = _svg_header(width, height)
    out.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>')
    out.append(
        f'<text x="36" y="44" font-family="{_FONT}" font-size="22" font-weight="700" fill="#14213d">'
        f"NMA forest plot vs {escape(reference)} (synthetic demo)</text>"
    )
    out.append(
        f'<text x="36" y="68" font-family="{_FONT}" font-size="12.5" fill="#4a5568">'
        f"{'Random' if fit.model == 're' else 'Common'}-effects network estimates, 95% CI, ordered by P-score "
        f"(τ² = {_num(fit.tau2, 4)})</text>"
    )

    top = 112.0
    row_height = 46.0
    ref_x = x_of(1.0 if log_scale else 0.0)
    bottom = top + row_height * len(order) - 18.0
    out.append(
        f'<line x1="{_num(ref_x)}" y1="{_num(top - 8)}" x2="{_num(ref_x)}" y2="{_num(bottom)}" '
        'stroke="#adb5bd" stroke-width="1" stroke-dasharray="4 4"/>'
    )

    for tick in ticks:
        x = x_of(tick)
        out.append(
            f'<line x1="{_num(x)}" y1="{_num(top - 8)}" x2="{_num(x)}" y2="{_num(bottom)}" '
            'stroke="#e5e9f0" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{_num(x)}" y="{_num(top - 16)}" font-family="{_FONT}" font-size="10.5" fill="#6b7280" text-anchor="middle">'
            f"{_num(tick, 2)}</text>"
        )

    out.append(
        f'<text x="{_num((left + right) / 2)}" y="{_num(bottom + 34)}" font-family="{_FONT}" '
        f'font-size="12" fill="#4a5568" text-anchor="middle">{escape(axis_title)}</text>'
    )
    out.append(
        f'<text x="866" y="{_num(top - 16)}" font-family="{_FONT}" font-size="11" font-weight="700" fill="#4a5568" text-anchor="middle">P-score</text>'
    )

    for i, (name, value, ci_low, ci_high, se) in enumerate(values):
        y = top + i * row_height
        p = fit.pscores[name]
        out.append(
            f'<text x="36" y="{_num(y + 5)}" font-family="{_FONT}" font-size="13" font-weight="600" fill="#14213d">{escape(name)}</text>'
        )
        if name == reference:
            out.append(
                f'<line x1="{_num(ref_x - 22)}" y1="{_num(y)}" '
                f'x2="{_num(ref_x + 22)}" y2="{_num(y)}" stroke="#14213d" stroke-width="2.2"/>'
            )
            out.append(
                f'<text x="676" y="{_num(y + 4)}" font-family="{_FONT}" font-size="11" fill="#6b7280">reference</text>'
            )
        else:
            xl, xr = x_of(ci_low), x_of(ci_high)
            xm = x_of(value)
            out.append(
                f'<line x1="{_num(xl)}" y1="{_num(y)}" x2="{_num(xr)}" y2="{_num(y)}" stroke="#14213d" stroke-width="1.4"/>'
            )
            out.append(
                f'<line x1="{_num(xl)}" y1="{_num(y - 5)}" x2="{_num(xl)}" y2="{_num(y + 5)}" stroke="#14213d" stroke-width="1.4"/>'
            )
            out.append(
                f'<line x1="{_num(xr)}" y1="{_num(y - 5)}" x2="{_num(xr)}" y2="{_num(y + 5)}" stroke="#14213d" stroke-width="1.4"/>'
            )
            size = 4.5 + 5.5 * math.sqrt(max(se, 1e-6) / max_se)
            out.append(
                f'<rect x="{_num(xm - size / 2)}" y="{_num(y - size / 2)}" width="{_num(size)}" height="{_num(size)}" fill="#2a6f97"/>'
            )
            out.append(
                f'<text x="676" y="{_num(y + 4)}" font-family="{_FONT}" font-size="11" fill="#33415c">'
                f"{_num(value, 2)} ({_num(ci_low, 2)}-{_num(ci_high, 2)})</text>"
            )
        bar_x, bar_w = 806.0, 120.0
        out.append(
            f'<rect x="{bar_x}" y="{_num(y - 6)}" width="{bar_w}" height="12" rx="3" fill="#eef1f6"/>'
        )
        out.append(
            f'<rect x="{bar_x}" y="{_num(y - 6)}" width="{_num(bar_w * p)}" height="12" rx="3" fill="#e9c46a"/>'
        )
        out.append(
            f'<text x="{_num(bar_x + bar_w + 8)}" y="{_num(y + 4)}" font-family="{_FONT}" font-size="10.5" fill="#6b7280">'
            f"{p:.3f}</text>"
        )

    out.append(
        f'<text x="36" y="{_num(height - 20)}" font-family="{_FONT}" font-size="10.5" fill="#8a94a6">'
        "Synthetic teaching data only — not a clinical recommendation.</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def pscore_forest_svg(fit: FitResult) -> str:
    """Backward-compatible alias for :func:`forest_svg`."""
    return forest_svg(fit)


def rankogram_svg(fit: FitResult) -> str:
    width = 900
    row_height = 42.0
    top = 120.0
    rows = fit.p_score_rows()
    height = int(top + row_height * len(rows) + 70)

    left, bar_left, bar_width = 36.0, 300.0, 380.0
    out = _svg_header(width, height)
    out.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>')
    out.append(
        f'<text x="{left}" y="46" font-family="{_FONT}" font-size="22" font-weight="700" fill="#14213d">'
        "Rankogram / P-score bar chart (synthetic demo)</text>"
    )
    out.append(
        f'<text x="{left}" y="70" font-family="{_FONT}" font-size="12.5" fill="#4a5568">'
        f"{'Random' if fit.model == 're' else 'Common'}-effects P-scores (Rücker and Schwarzer 2015); "
        f"small values {'are' if fit.small_values == 'good' else 'are not'} favourable</text>"
    )
    out.append(
        f'<text x="{bar_left}" y="{top - 18}" font-family="{_FONT}" font-size="11" font-weight="700" '
        f'fill="#4a5568">P-score</text>'
    )

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        x = bar_left + bar_width * tick
        out.append(
            f'<line x1="{_num(x)}" y1="{_num(top - 10)}" x2="{_num(x)}" y2="{_num(top + row_height * len(rows))}" '
            'stroke="#e5e9f0" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{_num(x)}" y="{_num(top + row_height * len(rows) + 20)}" font-family="{_FONT}" '
            f'font-size="10.5" fill="#6b7280" text-anchor="middle">{tick:.2f}</text>'
        )

    for i, (rank, name, value) in enumerate(rows):
        y = top + i * row_height
        out.append(
            f'<text x="{left}" y="{_num(y + 5)}" font-family="{_FONT}" font-size="12" fill="#6b7280">#{rank}</text>'
        )
        out.append(
            f'<text x="{left + 42}" y="{_num(y + 5)}" font-family="{_FONT}" font-size="13" font-weight="600" '
            f'fill="#14213d">{escape(name)}</text>'
        )
        fill = "#2a6f97" if name == fit.network.reference else "#e9c46a"
        out.append(
            f'<rect x="{bar_left}" y="{_num(y - 11)}" width="{_num(bar_width)}" height="22" rx="4" fill="#f1f3f7"/>'
        )
        out.append(
            f'<rect x="{bar_left}" y="{_num(y - 11)}" width="{_num(bar_width * value)}" height="22" rx="4" fill="{fill}"/>'
        )
        out.append(
            f'<text x="{_num(bar_left + bar_width + 14)}" y="{_num(y + 5)}" font-family="{_FONT}" font-size="11.5" '
            f'fill="#33415c">{value:.4f}</text>'
        )

    out.append(
        f'<text x="{left}" y="{_num(height - 22)}" font-family="{_FONT}" font-size="10.5" fill="#8a94a6">'
        "Synthetic teaching data only — P-scores rank treatments, they do not prove superiority.</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def write_svg(text: str, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return p

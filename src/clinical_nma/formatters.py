"""Deterministic export of league tables and summaries.

Supported formats: Markdown, LaTeX (booktabs), Word-friendly HTML
three-line tables, CSV and JSON.  Every float is formatted with a fixed
number of decimals so repeated renders are byte-identical.
"""

from __future__ import annotations

import csv
import html
import io
import json
import math

from .effects import MEASURES, back_transform
from .graph_nma import FitResult, NodeSplitRow, fit_payload, league_payload
from .stats_math import fmt, fmt_p, norm_ppf, quantize

__all__ = [
    "league_table",
    "fit_report",
    "nodesplit_table",
    "estimates_csv",
    "pscore_table",
    "heterogeneity_table",
]

_Z95 = norm_ppf(0.975)


def _scale(fit: FitResult, value: float) -> float:
    return back_transform(fit.network.measure, value)


def _digits(fit: FitResult) -> int:
    return MEASURES[fit.network.measure].digits


def _ci_text(fit: FitResult, low: float, high: float, digits: int | None = None) -> str:
    digits = _digits(fit) if digits is None else digits
    return f"{fmt(_scale(fit, low), digits)}–{fmt(_scale(fit, high), digits)}"


def _cell(fit: FitResult, effect: float, low: float, high: float, digits: int | None = None) -> str:
    digits = _digits(fit) if digits is None else digits
    return f"{fmt(_scale(fit, effect), digits)} ({_ci_text(fit, low, high, digits)})"


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|")


def _latex_escape(text: str) -> str:
    out = text.replace("\\", r"\textbackslash{}")
    for char, repl in {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }.items():
        out = out.replace(char, repl)
    return out


def _html_escape(text: str) -> str:
    return html.escape(text, quote=True)


def _league_cells(fit: FitResult, show_direct: bool):
    rows = []
    for i, a in enumerate(fit.treatments):
        cells = []
        for j, b in enumerate(fit.treatments):
            if i == j:
                cells.append(("name", a))
            elif i > j:
                effect, _se, low, high = fit.estimate(a, b)
                cells.append(("nma", _cell(fit, effect, low, high)))
            else:
                direct = fit.direct.get(fit.network.pair_key(a, b))
                if show_direct and direct is not None:
                    de, dse, _ = direct
                    if fit.network.pair_key(a, b)[0] != a:
                        de = -de
                    cells.append(("direct", _cell(fit, de, de - _Z95 * dse, de + _Z95 * dse)))
                else:
                    cells.append(("empty", ""))
        rows.append((a, cells))
    return rows


def league_table(fit: FitResult, output_format: str = "md", show_direct: bool = False) -> str:
    fmt_name = output_format.lower()
    if fmt_name == "json":
        return json.dumps(league_payload(fit, show_direct), indent=2, ensure_ascii=False)
    if fmt_name == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["treatment"] + list(fit.treatments))
        for name, cells in _league_cells(fit, show_direct):
            writer.writerow([name] + [value for _, value in cells])
        return buf.getvalue()
    rows = _league_cells(fit, show_direct)
    if fmt_name == "md":
        header = "| Treatment | " + " | ".join(_md_escape(t) for t in fit.treatments) + " |"
        sep = "|" + "|".join(["---"] * (len(fit.treatments) + 1)) + "|"
        lines = [header, sep]
        for name, cells in rows:
            rendered = []
            for kind, value in cells:
                if kind == "name":
                    rendered.append(f"**{_md_escape(value)}**")
                else:
                    rendered.append(value)
            lines.append(f"| **{_md_escape(name)}** | " + " | ".join(rendered) + " |")
        return "\n".join(lines) + "\n"
    if fmt_name == "latex":
        n = len(fit.treatments)
        lines = [r"\begin{tabular}{l" + "c" * n + "}", r"\toprule"]
        lines.append(" & " + " & ".join(_latex_escape(t) for t in fit.treatments) + r" \\")
        lines.append(r"\midrule")
        for name, cells in rows:
            rendered = []
            for kind, value in cells:
                if kind == "name":
                    rendered.append(r"\textbf{" + _latex_escape(value) + "}")
                else:
                    rendered.append(value.replace("–", "--"))
            lines.append(_latex_escape(name) + " & " + " & ".join(rendered) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(lines) + "\n"
    if fmt_name == "html":
        lines = [
            '<table class="league">',
            "<thead><tr><th>Treatment</th>"
            + "".join(f"<th>{_html_escape(t)}</th>" for t in fit.treatments)
            + "</tr></thead>",
            "<tbody>",
        ]
        for name, cells in rows:
            parts = []
            for kind, value in cells:
                if kind == "name":
                    parts.append(f'<th scope="row">{_html_escape(value)}</th>')
                elif kind == "empty":
                    parts.append("<td>—</td>")
                else:
                    parts.append(f"<td>{_html_escape(value)}</td>")
            lines.append("<tr>" + "".join(parts) + "</tr>")
        lines += ["</tbody>", "</table>"]
        return "\n".join(lines) + "\n"
    raise ValueError(f"unsupported format: {fmt_name}")


def _heterogeneity_rows(fit: FitResult):
    return [
        ("Total", fit.Q, fit.df, fit.p_Q, 100.0 * fit.I2),
        ("Within designs", fit.Q_within, fit.df_within, fit.p_within, 100.0 * fit.I2_within),
        ("Between designs", fit.Q_between, fit.df_between, fit.p_between, 100.0 * fit.I2_between),
    ]


def heterogeneity_table(fit: FitResult, output_format: str = "md") -> str:
    fmt_name = output_format.lower()
    rows = _heterogeneity_rows(fit)
    if fmt_name == "json":
        return json.dumps(
            {
                "schema": "clinical-nma/heterogeneity/v1",
                "tau2": quantize(fit.tau2),
                "tau_method": fit.tau_method,
                "parts": [
                    {
                        "component": label,
                        "Q": quantize(q),
                        "df": df,
                        "p": quantize(p),
                        "I2_percent": quantize(100.0 * i2),
                    }
                    for label, q, df, p, i2 in rows
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    if fmt_name == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["component", "Q", "df", "p", "I2_percent"])
        for label, q, df, p, i2 in rows:
            writer.writerow([label, fmt(q, 3), df, fmt_p(p), fmt(100.0 * i2, 1)])
        return buf.getvalue()
    if fmt_name == "md":
        lines = ["| Component | Q | df | p | I² |", "|---|---:|---:|---:|---:|"]
        for label, q, df, p, i2 in rows:
            lines.append(f"| {label} | {fmt(q, 3)} | {df} | {fmt_p(p)} | {fmt(100.0 * i2, 1)}% |")
        return "\n".join(lines) + "\n"
    if fmt_name == "html":
        lines = [
            '<table class="meta"><thead><tr><th>Component</th><th>Q</th><th>df</th><th>p</th>'
            "<th>I²</th></tr></thead><tbody>"
        ]
        for label, q, df, p, i2 in rows:
            lines.append(
                f"<tr><td>{_html_escape(label)}</td><td>{fmt(q, 3)}</td><td>{df}</td>"
                f"<td>{fmt_p(p)}</td><td>{fmt(100.0 * i2, 1)}%</td></tr>"
            )
        lines.append("</tbody></table>")
        return "\n".join(lines) + "\n"
    if fmt_name == "latex":
        lines = [
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Component & $Q$ & df & $p$ & $I^2$ \\",
            r"\midrule",
        ]
        for label, q, df, p, i2 in rows:
            lines.append(f"{label} & {fmt(q, 3)} & {df} & {fmt_p(p)} & {fmt(100.0 * i2, 1)}\\% \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(lines) + "\n"
    raise ValueError(f"unsupported format: {fmt_name}")


def pscore_table(fit: FitResult, output_format: str = "md") -> str:
    fmt_name = output_format.lower()
    rows = fit.p_score_rows()
    if fmt_name == "json":
        return json.dumps(
            {
                "schema": "clinical-nma/pscore/v1",
                "small_values": fit.small_values,
                "ranking": [
                    {"rank": rank, "treatment": name, "p_score": quantize(value)}
                    for rank, name, value in rows
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    if fmt_name == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(["rank", "treatment", "p_score"])
        for rank, name, value in rows:
            writer.writerow([rank, name, fmt(value, 4)])
        return buf.getvalue()
    if fmt_name == "md":
        lines = ["| Rank | Treatment | P-score |", "|---:|---|---:|"]
        for rank, name, value in rows:
            lines.append(f"| {rank} | {_md_escape(name)} | {fmt(value, 4)} |")
        return "\n".join(lines) + "\n"
    if fmt_name == "latex":
        lines = [r"\begin{tabular}{rlr}", r"\toprule", r"Rank & Treatment & P-score \\", r"\midrule"]
        for rank, name, value in rows:
            lines.append(f"{rank} & {_latex_escape(name)} & {fmt(value, 4)} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(lines) + "\n"
    if fmt_name == "html":
        lines = [
            '<table class="meta"><thead><tr><th>Rank</th><th>Treatment</th><th>P-score</th>'
            "</tr></thead><tbody>"
        ]
        for rank, name, value in rows:
            lines.append(f"<tr><td>{rank}</td><td>{_html_escape(name)}</td><td>{fmt(value, 4)}</td></tr>")
        lines.append("</tbody></table>")
        return "\n".join(lines) + "\n"
    raise ValueError(f"unsupported format: {fmt_name}")


def _report_md(fit: FitResult, show_direct: bool) -> str:
    net = fit.network
    lines = [
        "# Frequentist graph-theoretical network meta-analysis",
        "",
        f"- Model: **{'random effects' if fit.model == 're' else 'common (fixed) effects'}**",
        f"- Effect measure: **{net.measure_info.label} ({net.measure})**",
        f"- Reference: **{net.reference}**",
        f"- Treatments: {net.K}; studies: {net.n_studies}; pairwise comparisons: {net.n_comparisons}; edges: {len(net.edge_studies)}",
        f"- Multi-arm studies: {', '.join(net.multi_arm_studies) if net.multi_arm_studies else 'none'}",
        f"- Designs: {', '.join(' + '.join(d) for d in sorted(net.designs))}",
        f"- τ² ({fit.tau_method}): **{fmt(fit.tau2, 6)}**",
        "",
        "## Heterogeneity and inconsistency",
        "",
        "| Component | Q | df | p | I² |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, q, df, p, i2 in _heterogeneity_rows(fit):
        lines.append(f"| {label} | {fmt(q, 3)} | {df} | {fmt_p(p)} | {fmt(i2, 1)}% |")
    lines += [
        "",
        "## P-score ranking",
        "",
        "| Rank | Treatment | P-score |",
        "|---:|---|---:|",
    ]
    for rank, name, value in fit.p_score_rows():
        lines.append(f"| {rank} | {name} | {fmt(value, 4)} |")
    lines += [
        "",
        "## League table",
        "",
        "Lower triangle: network estimate (row vs column). "
        + ("Upper triangle: direct estimate (row vs column)." if show_direct else "Upper triangle omitted."),
        "",
        league_table(fit, "md", show_direct).rstrip(),
    ]
    return "\n".join(lines) + "\n"


def _report_latex(fit: FitResult, show_direct: bool) -> str:
    net = fit.network
    lines = [
        r"\documentclass{article}",
        r"\usepackage{booktabs}",
        r"\begin{document}",
        r"\section*{Frequentist graph-theoretical network meta-analysis}",
        r"\noindent Model: " + ("random effects" if fit.model == "re" else "common effects")
        + r"; measure: " + net.measure + r"; reference: " + _latex_escape(net.reference)
        + r"; $\tau^2 = " + fmt(fit.tau2, 6) + r"$.",
        "",
        r"\subsection*{Heterogeneity and inconsistency}",
        heterogeneity_table(fit, "latex").rstrip(),
        "",
        r"\subsection*{P-score ranking}",
        pscore_table(fit, "latex").rstrip(),
        "",
        r"\subsection*{League table}",
        league_table(fit, "latex", show_direct).rstrip(),
        r"\end{document}",
    ]
    return "\n".join(lines) + "\n"


def _report_html(fit: FitResult, show_direct: bool) -> str:
    net = fit.network
    return "\n".join(
        [
            "<!DOCTYPE html>",
            '<html lang="en"><head><meta charset="utf-8">',
            "<title>Network meta-analysis report</title>",
            "<style>body{font-family:Calibri,Arial,sans-serif;max-width:980px;margin:32px auto;color:#1b1b1b}"
            "h1{font-size:22px}h2{font-size:16px;margin-top:26px}"
            "table{border-collapse:collapse;font-size:13px;margin:10px 0 18px}"
            "th,td{padding:5px 9px;text-align:center}"
            "table.league{border-top:2px solid #111;border-bottom:2px solid #111}"
            "table.league thead tr{border-bottom:1px solid #111}"
            "table.league th[scope=row]{text-align:left;font-weight:600}"
            "table.meta{border-top:1.5px solid #111;border-bottom:1.5px solid #111}"
            "table.meta thead tr{border-bottom:1px solid #111}"
            "</style></head><body>",
            "<h1>Frequentist graph-theoretical network meta-analysis</h1>",
            f"<p>Model: <b>{'random effects' if fit.model == 're' else 'common effects'}</b>; "
            f"measure: <b>{_html_escape(net.measure_info.label)} ({net.measure})</b>; "
            f"reference: <b>{_html_escape(net.reference)}</b>; τ² = <b>{fmt(fit.tau2, 6)}</b>.</p>",
            f"<p>{net.K} treatments, {net.n_studies} studies, {net.n_comparisons} pairwise comparisons. "
            f"Multi-arm studies: {_html_escape(', '.join(net.multi_arm_studies) if net.multi_arm_studies else 'none')}.</p>",
            "<h2>Heterogeneity and inconsistency</h2>",
            heterogeneity_table(fit, "html").rstrip(),
            "<h2>P-score ranking</h2>",
            pscore_table(fit, "html").rstrip(),
            "<h2>League table</h2>",
            league_table(fit, "html", show_direct).rstrip(),
            "</body></html>",
        ]
    ) + "\n"


def fit_report(fit: FitResult, output_format: str = "md", show_direct: bool = False) -> str:
    fmt_name = output_format.lower()
    if fmt_name == "json":
        return json.dumps(fit_payload(fit), indent=2, ensure_ascii=False)
    if fmt_name == "csv":
        return estimates_csv(fit)
    if fmt_name == "md":
        return _report_md(fit, show_direct)
    if fmt_name == "latex":
        return _report_latex(fit, show_direct)
    if fmt_name == "html":
        return _report_html(fit, show_direct)
    raise ValueError(f"unsupported format: {fmt_name}")


def estimates_csv(fit: FitResult) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        [
            "treat1",
            "treat2",
            "measure",
            "model",
            "effect",
            "ci_low",
            "ci_high",
            "analysis_effect",
            "se",
            "p_score_treat1",
            "p_score_treat2",
        ]
    )
    for i, a in enumerate(fit.treatments):
        for j in range(i + 1, len(fit.treatments)):
            b = fit.treatments[j]
            effect, se, low, high = fit.estimate(a, b)
            writer.writerow(
                [
                    a,
                    b,
                    fit.network.measure,
                    fit.model,
                    fmt(_scale(fit, effect), 4),
                    fmt(_scale(fit, low), 4),
                    fmt(_scale(fit, high), 4),
                    fmt(effect, 6),
                    fmt(se, 6),
                    fmt(fit.pscores[a], 4),
                    fmt(fit.pscores[b], 4),
                ]
            )
    return buf.getvalue()


def _nodesplit_view(fit: FitResult, row: NodeSplitRow):
    if fit.network.measure_info.log_scale:
        direct = (
            math.exp(row.direct),
            math.exp(row.direct - _Z95 * row.se_direct),
            math.exp(row.direct + _Z95 * row.se_direct),
        )
        indirect = (
            math.exp(row.indirect),
            math.exp(row.indirect - _Z95 * row.se_indirect),
            math.exp(row.indirect + _Z95 * row.se_indirect),
        )
        ratio = (
            math.exp(row.diff),
            math.exp(row.diff - _Z95 * row.se_diff),
            math.exp(row.diff + _Z95 * row.se_diff),
        )
        return direct, indirect, ratio, fit.network.measure, "Ratio of effects"
    direct = (row.direct, row.direct - _Z95 * row.se_direct, row.direct + _Z95 * row.se_direct)
    indirect = (row.indirect, row.indirect - _Z95 * row.se_indirect, row.indirect + _Z95 * row.se_indirect)
    ratio = (row.diff, row.diff - _Z95 * row.se_diff, row.diff + _Z95 * row.se_diff)
    return direct, indirect, ratio, fit.network.measure, "Difference"


def nodesplit_table(rows: list[NodeSplitRow], fit: FitResult, output_format: str = "md") -> str:
    mode = output_format.lower()
    entries = []
    for row in rows:
        direct, indirect, ratio, measure, label = _nodesplit_view(fit, row)
        entries.append(
            {
                "comparison": f"{row.treat1} vs {row.treat2}",
                "treat1": row.treat1,
                "treat2": row.treat2,
                "studies": row.studies,
                "direct": direct,
                "indirect": indirect,
                "ratio": ratio,
                "z": row.z,
                "p": row.p,
                "measure": measure,
                "ratio_label": label,
                "log_direct": row.direct,
                "log_indirect": row.indirect,
                "log_diff": row.diff,
                "se_direct": row.se_direct,
                "se_indirect": row.se_indirect,
                "se_diff": row.se_diff,
            }
        )
    if mode == "json":
        payload = []
        for e in entries:
            payload.append(
                {
                    "treat1": e["treat1"],
                    "treat2": e["treat2"],
                    "studies": e["studies"],
                    "analysis_direct": quantize(e["log_direct"]),
                    "se_direct": quantize(e["se_direct"]),
                    "analysis_indirect": quantize(e["log_indirect"]),
                    "se_indirect": quantize(e["se_indirect"]),
                    "analysis_diff": quantize(e["log_diff"]),
                    "se_diff": quantize(e["se_diff"]),
                    "z": quantize(e["z"]),
                    "p": quantize(e["p"]),
                    "direct": [quantize(x) for x in e["direct"]],
                    "indirect": [quantize(x) for x in e["indirect"]],
                    "ratio": [quantize(x) for x in e["ratio"]],
                    "measure": e["measure"],
                }
            )
        return json.dumps(
            {"schema": "clinical-nma/nodesplit/v1", "model": fit.model, "rows": payload},
            indent=2,
            ensure_ascii=False,
        )

    def cell(triple):
        return f"{fmt(triple[0], 2)} ({fmt(triple[1], 2)}–{fmt(triple[2], 2)})"

    if mode == "md":
        lines = [
            "| Comparison | k | Direct | Indirect | Ratio / difference | z | p |",
            "|---|---:|---|---|---|---:|---:|",
        ]
        for e in entries:
            lines.append(
                f"| {e['comparison']} | {e['studies']} | {cell(e['direct'])} | {cell(e['indirect'])} "
                f"| {cell(e['ratio'])} | {fmt(e['z'], 2)} | {fmt_p(e['p'])} |"
            )
        return "\n".join(lines) + "\n"
    if mode == "latex":
        lines = [
            r"\begin{tabular}{lrlllrr}",
            r"\toprule",
            r"Comparison & $k$ & Direct & Indirect & Ratio & $z$ & $p$ \\",
            r"\midrule",
        ]
        for e in entries:
            lines.append(
                _latex_escape(e["comparison"])
                + f" & {e['studies']} & {cell(e['direct'])} & {cell(e['indirect'])} & "
                f"{cell(e['ratio'])} & {fmt(e['z'], 2)} & {fmt_p(e['p'])} \\\\"
            )
        lines += [r"\bottomrule", r"\end{tabular}"]
        return "\n".join(lines) + "\n"
    if mode == "html":
        lines = [
            '<table class="meta"><thead><tr><th>Comparison</th><th>k</th><th>Direct</th><th>Indirect</th>'
            "<th>Ratio / difference</th><th>z</th><th>p</th></tr></thead><tbody>"
        ]
        for e in entries:
            lines.append(
                f"<tr><td>{_html_escape(e['comparison'])}</td><td>{e['studies']}</td>"
                f"<td>{cell(e['direct'])}</td><td>{cell(e['indirect'])}</td>"
                f"<td>{cell(e['ratio'])}</td><td>{fmt(e['z'], 2)}</td><td>{fmt_p(e['p'])}</td></tr>"
            )
        lines.append("</tbody></table>")
        return "\n".join(lines) + "\n"
    raise ValueError(f"unsupported format: {mode}")

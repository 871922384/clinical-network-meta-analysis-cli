"""Command line interface for clinical-nma."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .formatters import fit_report, league_table, nodesplit_table
from .graph_nma import NMAError, connectivity_report, fit_network, load_network, node_split
from .methods import method_references, methods_paragraph
from .svg_plots import forest_svg, network_geometry_svg, rankogram_svg, write_svg

_FORMATS = ("md", "latex", "html", "csv", "json")
_MEASURES = ("OR", "RR", "RD", "MD", "SMD", "GEN")


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", help="CSV or JSON file with contrast-level or arm-level data")
    parser.add_argument("--reference", default=None, help="reference treatment (default: Placebo if present)")
    parser.add_argument("--model", choices=("re", "fe"), default="re", help="random (re) or common (fe) effects")
    parser.add_argument(
        "--measure",
        choices=_MEASURES,
        default=None,
        help="effect measure; defaults to OR for binary arms, MD for continuous arms, GEN for contrasts",
    )
    parser.add_argument("--format", choices=_FORMATS, default="md", help="output format")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clinical-nma",
        description=(
            "Frequentist graph-theoretical network meta-analysis (Rücker 2012): "
            "multi-arm adjustment, league table, P-score, Q decomposition and node-splitting."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit", help="fit the network and print the full report")
    _common(fit)
    fit.add_argument("--small-values", choices=("good", "bad"), default="good", help="direction of benefit for P-scores")
    fit.add_argument("--network-svg", default=None, help="write the network geometry SVG to this path")
    fit.add_argument("--forest-svg", default=None, help="write the NMA forest SVG to this path")
    fit.add_argument("--rankogram-svg", default=None, help="write the P-score rankogram SVG to this path")
    fit.add_argument("--exp", action="store_true", help="show direct estimates in the upper triangle")
    fit.add_argument("--methods", action="store_true", help="append a methods paragraph")
    fit.add_argument("--data-note", default=None, help="optional sentence appended to the methods paragraph")

    league = sub.add_parser("league", help="print the all-pairs league table")
    _common(league)
    league.add_argument("--exp", action="store_true", help="show direct estimates in the upper triangle")

    split = sub.add_parser("nodesplit", help="direct versus indirect evidence for every closed loop edge")
    _common(split)

    methods = sub.add_parser("methods", help="print only the methods paragraph")
    _common(methods)
    methods.add_argument("--data-note", default=None, help="optional sentence appended to the paragraph")
    methods.add_argument("--references", action="store_true", help="append the methodological references")

    diag = sub.add_parser("diagnostics", help="connectivity and design diagnostics")
    _common(diag)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        net = load_network(args.input, reference=args.reference, measure=args.measure)
        if args.command == "diagnostics":
            fit = fit_network(net, model=args.model, reference=args.reference)
            payload = {
                "schema": "clinical-nma/diagnostics/v1",
                "measure": net.measure,
                "reference": net.reference,
                "treatments": net.treatments,
                "studies": net.n_studies,
                "comparisons": net.n_comparisons,
                "multi_arm_studies": net.multi_arm_studies,
                "designs": {" + ".join(d): len(blocks) for d, blocks in sorted(net.designs.items())},
                "connectivity": connectivity_report(net),
                "tau2": fit.tau2,
            }
            if args.format == "json":
                sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            elif args.format == "csv":
                sys.stdout.write("field,value\n")
                for key in ("measure", "reference", "studies", "comparisons"):
                    sys.stdout.write(f"{key},{payload[key]}\n")
                sys.stdout.write(f"connected,{payload['connectivity']['connected']}\n")
                sys.stdout.write(f"components,{payload['connectivity']['n_components']}\n")
            else:
                lines = [
                    "# Network diagnostics",
                    "",
                    f"- Measure: **{net.measure}**",
                    f"- Reference: **{net.reference}**",
                    f"- Treatments: {net.K}",
                    f"- Studies: {net.n_studies}",
                    f"- Pairwise comparisons: {net.n_comparisons}",
                    f"- Connected: **{payload['connectivity']['connected']}** "
                    f"({payload['connectivity']['n_components']} component(s))",
                    f"- Multi-arm studies: {', '.join(net.multi_arm_studies) or 'none'}",
                    f"- Designs: {', '.join(' + '.join(d) for d in sorted(net.designs))}",
                ]
                sys.stdout.write("\n".join(lines) + "\n")
            return 0
        if args.command == "nodesplit":
            fit = fit_network(net, model=args.model, reference=args.reference)
            rows = node_split(net, model=args.model, reference=args.reference)
            sys.stdout.write(nodesplit_table(rows, fit, output_format=args.format))
            return 0
        fit = fit_network(
            net,
            model=args.model,
            small_values=getattr(args, "small_values", "good"),
            reference=args.reference,
        )
        if args.command == "league":
            sys.stdout.write(league_table(fit, output_format=args.format, show_direct=args.exp))
            return 0
        if args.command == "methods":
            text = methods_paragraph(
                fit,
                version=__version__,
                nodesplit=node_split(net, model=args.model, reference=args.reference),
                data_note=args.data_note,
            )
            sys.stdout.write(text + "\n")
            if args.references:
                sys.stdout.write("\n## References\n\n" + method_references() + "\n")
            return 0
        if args.command == "fit":
            text = fit_report(fit, output_format=args.format, show_direct=args.exp)
            sys.stdout.write(text)
            if args.methods:
                paragraph = methods_paragraph(
                    fit,
                    version=__version__,
                    nodesplit=node_split(net, model=args.model, reference=args.reference),
                    data_note=args.data_note,
                )
                sys.stdout.write("\n## Methods\n\n" + paragraph + "\n")
            if args.network_svg:
                write_svg(network_geometry_svg(net), args.network_svg)
            if args.forest_svg:
                write_svg(forest_svg(fit), args.forest_svg)
            if args.rankogram_svg:
                write_svg(rankogram_svg(fit), args.rankogram_svg)
            return 0
        parser.error("unknown command")
    except NMAError as exc:
        print(f"clinical-nma: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"clinical-nma: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

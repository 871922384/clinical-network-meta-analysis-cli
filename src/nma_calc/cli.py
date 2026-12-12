"""Command line interface for nma-calc."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .formatters import fit_report, league_table, nodesplit_table
from .graph_nma import NMAError, fit_network, load_network, node_split
from .svg_plots import network_geometry_svg, pscore_forest_svg, write_svg

_FORMATS = ("md", "latex", "html", "csv", "json")


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("csv", help="CSV file with contrast-level or arm-level data")
    parser.add_argument("--reference", default=None, help="reference treatment (default: Placebo if present)")
    parser.add_argument("--model", choices=("re", "fe"), default="re", help="random (re) or common (fe) effects")
    parser.add_argument("--format", choices=_FORMATS, default="md", help="output format")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nma-calc",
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
    fit.add_argument("--forest-svg", default=None, help="write the P-score forest SVG to this path")
    fit.add_argument("--exp", action="store_true", help="show direct estimates in the upper triangle")

    league = sub.add_parser("league", help="print the all-pairs league table")
    _common(league)
    league.add_argument("--exp", action="store_true", help="show direct estimates in the upper triangle")

    split = sub.add_parser("nodesplit", help="direct versus indirect evidence for every closed loop edge")
    _common(split)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        net = load_network(args.csv, reference=args.reference)
        if args.command == "nodesplit":
            fit = fit_network(net, model=args.model)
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
        if args.command == "fit":
            sys.stdout.write(fit_report(fit, output_format=args.format, show_direct=args.exp))
            if args.network_svg:
                write_svg(network_geometry_svg(net), args.network_svg)
            if args.forest_svg:
                write_svg(pscore_forest_svg(fit), args.forest_svg)
            return 0
        parser.error("unknown command")
    except NMAError as exc:
        print(f"nma-calc: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"nma-calc: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

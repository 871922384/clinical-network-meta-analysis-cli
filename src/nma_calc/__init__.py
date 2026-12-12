"""Zero-dependency frequentist graph-theoretical network meta-analysis."""

from .graph_nma import (
    FitResult,
    Network,
    NMAError,
    StudyBlock,
    bucher_indirect,
    fit_network,
    load_network,
    load_network_rows,
    node_split,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "FitResult",
    "Network",
    "NMAError",
    "StudyBlock",
    "bucher_indirect",
    "fit_network",
    "load_network",
    "load_network_rows",
    "node_split",
]

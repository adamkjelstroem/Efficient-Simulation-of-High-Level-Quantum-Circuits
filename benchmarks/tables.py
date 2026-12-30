"""Formats the stored results as tables."""

import json

from tabulate import tabulate

from benchmarks.runner import OURS, OURS_TRANSPILED
from benchmarks.suite import RESULTS

METHOD_HEADERS = {
    "ours_direct": "Ours (direct)",
    OURS: "Ours",
    OURS_TRANSPILED: "Ours (transpiled)",
    "matrix_product_state": "MPS",
    "statevector": "State vector",
    "density_matrix": "Density matrix",
    "extended_stabilizer": "Ext. stabilizer",
}

# the columns that describe the instance, and their headers
INSTANCE_HEADERS = {
    "cvo_qram": {"entries": "Entries", "bits": "Bits"},
    "comparator": {"size": "Bits per number"},
    "oracles": {"truth_table_hex": "Truth table"},
    "oracles_chained": {"oracles": "Oracles"},
    "grover": {"qubits": "Qubits"},
    "grover_cnf": {"variables": "Variables"},
}


def load_results(benchmark: str) -> list[dict]:
    results = [json.loads(p.read_text()) for p in (RESULTS / benchmark).glob("*.json")]
    return sorted(results, key=lambda r: [r[k] for k in INSTANCE_HEADERS[benchmark]])


def format_time(time) -> str:
    if isinstance(time, str):
        return time
    for unit, seconds in (("ms", 0.001), ("s", 1), ("mins", 60)):
        limit = {"ms": 1, "s": 60, "mins": 3600}[unit]
        if time < limit:
            break
    else:
        unit, seconds = "hrs", 3600
    value = time / seconds
    if value >= 10:
        return f"{value:.0f} {unit}"
    return f"{value:.1f} {unit}" if value >= 1 else f"{value:.2g} {unit}"


# 'table_format' is a format of tabulate, such as "github" or "latex"
def make_table(benchmark: str, table_format: str = "github") -> str:
    results = load_results(benchmark)
    if not results:
        return "no results"

    columns = INSTANCE_HEADERS[benchmark]
    methods = [m for m in METHOD_HEADERS if m in results[0]["times_s"]]
    bold = "\\textbf{{{}}}" if table_format.startswith("latex") else "**{}**"

    rows = []
    for result in results:
        times = [result["times_s"].get(m, "") for m in methods]
        fastest = min((t for t in times if not isinstance(t, str)), default=None)
        rows.append(
            [result[c] for c in columns]
            + [
                bold.format(format_time(t)) if t == fastest else format_time(t)
                for t in times
            ]
        )
    return tabulate(
        rows,
        [*columns.values(), *(METHOD_HEADERS[m] for m in methods)],
        tablefmt="latex_raw" if table_format == "latex" else table_format,
        disable_numparse=True,
    )

"""Command line interface, see README.md."""

import argparse
import json
import platform
from importlib.metadata import version

from benchmarks.suite import BENCHMARKS, RESULTS


def write_environment():
    environment = {
        "machine": platform.machine(),
        "system": platform.system(),
        "python": platform.python_version(),
        **{name: version(name) for name in ("numpy", "qiskit", "qiskit-aer")},
    }
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "environment.json"
    path.write_text(json.dumps(environment, indent=4) + "\n")


def _benchmark_names(args) -> list[str]:
    return list(BENCHMARKS) if "all" in args.benchmarks else args.benchmarks


def main():
    parser = argparse.ArgumentParser(prog="python -m benchmarks")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run benchmarks and store the results")
    run.add_argument("benchmarks", nargs="+", choices=[*BENCHMARKS, "all"])
    run.add_argument("--timeout", type=float, default=120, help="seconds per run")
    run.add_argument("--max-size", type=int, default=1000, help="skip larger instances")

    table = commands.add_parser("table", help="print the stored results")
    table.add_argument("benchmarks", nargs="+", choices=[*BENCHMARKS, "all"])
    table.add_argument("--format", default="github", help="e.g. github or latex")

    commands.add_parser("plot", help="plot the stored results to results/plot.png")

    args = parser.parse_args()
    if args.command == "plot":
        from benchmarks.plot import make_plot

        make_plot()
    elif args.command == "run":
        write_environment()
        for name in _benchmark_names(args):
            print(name, flush=True)
            BENCHMARKS[name](args.timeout, args.max_size)
    else:
        from benchmarks.tables import make_table

        for name in _benchmark_names(args):
            print(f"\n{name}\n\n{make_table(name, args.format)}")


if __name__ == "__main__":
    main()

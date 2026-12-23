"""Command line interface.

Exit codes: 0 done, 1 findings at the level of --fail-on, 2 the input cannot be used.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from flightbox import __version__
from flightbox.demo import write_demo_flights, write_fleet_flights
from flightbox.errors import DamagedLogError, FlightboxError
from flightbox.fleet import Fleet, open_fleet
from flightbox.readers import read_log
from flightbox.report.html import VERDICTS, render_fleet, render_flight, trend_text
from flightbox.report.json_output import to_dict
from flightbox.rules import Diagnosis, Severity, diagnose
from flightbox.synth.evaluate import make_cases, run_cases, score, to_markdown
from flightbox.thresholds import Thresholds, load_thresholds

DAMAGED_HINT = "Use --allow-damaged to read what is left."


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # A Windows console may not be able to print units such as m/s².
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # type: ignore[union-attr]
    arguments = _parser().parse_args(argv)
    try:
        return arguments.run(arguments)
    except DamagedLogError as error:
        print(f"flightbox: {error}. {DAMAGED_HINT}", file=sys.stderr)
    except FlightboxError as error:
        print(f"flightbox: {error}", file=sys.stderr)
    except OSError as error:
        print(f"flightbox: {error.filename or ''}: {error.strerror}", file=sys.stderr)
    return 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flightbox", description="Post-flight diagnostics for ArduPilot and PX4 logs."
    )
    parser.add_argument("--version", action="version", version=f"flightbox {__version__}")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    reading = argparse.ArgumentParser(add_help=False)
    reading.add_argument("--thresholds", type=Path, metavar="TOML", help="your own limits")
    reading.add_argument(
        "--allow-damaged", action="store_true", help="read what is left of a damaged log"
    )
    reading.add_argument(
        "--cells", type=_positive, metavar="N", help="cells in series, if the log does not say"
    )

    analyze = commands.add_parser("analyze", parents=[reading], help="diagnose one flight log")
    analyze.add_argument("log", type=Path, help="DataFlash .bin or PX4 .ulg file")
    analyze.add_argument("--html", type=Path, metavar="FILE", help="write the report")
    analyze.add_argument("--json", metavar="FILE", help="write JSON, - for standard output")
    analyze.add_argument(
        "--fail-on", choices=["warning", "critical"], help="exit with 1 on such a finding"
    )
    analyze.set_defaults(run=_analyze)

    fleet = commands.add_parser("fleet", help="history per airframe and battery")
    actions = fleet.add_subparsers(required=True, metavar="ACTION")
    add = actions.add_parser("add", parents=[reading], help="diagnose logs and store the results")
    add.add_argument("logs", type=Path, nargs="+")
    add.add_argument("--airframe", required=True, help="your name for the aircraft")
    add.add_argument("--battery", help="your name for the battery pack")
    add.set_defaults(run=_fleet_add)
    show = actions.add_parser("show", help="print the trends")
    show.set_defaults(run=_fleet_show)
    report = actions.add_parser("report", help="write the history as an HTML page")
    report.add_argument("--html", type=Path, required=True, metavar="FILE")
    report.set_defaults(run=_fleet_report)
    for action in (add, show, report):
        action.add_argument("--db", type=Path, default=Path("fleet.sqlite"), metavar="FILE")
    for action in (show, report):
        action.add_argument("--thresholds", type=Path, metavar="TOML", help="your own limits")

    demo = commands.add_parser("demo", help="create synthetic flights and their reports")
    demo.add_argument("folder", type=Path)
    demo.set_defaults(run=_demo)

    evaluate = commands.add_parser(
        "evaluate", help="measure precision and recall on synthetic flights"
    )
    evaluate.add_argument("--per-fault", type=_positive, default=12, metavar="N")
    evaluate.add_argument("--healthy", type=_positive, default=60, metavar="N")
    evaluate.add_argument("--output", type=Path, metavar="FILE", help="also write Markdown")
    evaluate.set_defaults(run=_evaluate)
    return parser


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def _analyze(arguments: argparse.Namespace) -> int:
    thresholds = load_thresholds(arguments.thresholds)
    log = read_log(arguments.log, allow_damaged=arguments.allow_damaged, cells=arguments.cells)
    diagnosis = diagnose(log, thresholds)
    if arguments.html:
        _write(arguments.html, render_flight(diagnosis, thresholds))
    if arguments.json:
        text = json.dumps(to_dict(diagnosis), indent=2, ensure_ascii=False, allow_nan=False)
        if arguments.json == "-":
            print(text)
        else:
            _write(Path(arguments.json), text + "\n")
    if arguments.json != "-":
        _print_summary(diagnosis)
    severities = {f.severity for f in diagnosis.findings}
    failed = Severity.CRITICAL in severities or (arguments.fail_on == "warning" and severities)
    return 1 if arguments.fail_on and failed else 0


def _print_summary(diagnosis: Diagnosis) -> None:
    log = diagnosis.log
    print(f"{log.name}: {VERDICTS[diagnosis.verdict][1]}")
    if log.damaged:
        print("  The log is damaged. Only the readable part was checked.")
    for f in diagnosis.findings:
        print(f"  {f.severity.value.upper():8} {f.title}. {f.summary}")
        print(f"           {f.advice}")
    print(f"  {len(diagnosis.passed)} checks passed, {len(diagnosis.skipped)} not run")
    for check, reason in diagnosis.skipped.items():
        print(f"           {check}: {reason}")


def _fleet_add(arguments: argparse.Namespace) -> int:
    thresholds = load_thresholds(arguments.thresholds)
    failed = False
    with open_fleet(arguments.db, create=True) as fleet:
        for path in arguments.logs:
            # One bad file must not stop a batch, but the exit code still tells.
            try:
                log = read_log(path, allow_damaged=arguments.allow_damaged, cells=arguments.cells)
            except (FlightboxError, OSError) as error:
                print(f"flightbox: {error}", file=sys.stderr)
                failed = True
                continue
            diagnosis = diagnose(log, thresholds)
            if fleet.add(diagnosis, arguments.airframe, arguments.battery):
                print(f"{path.name}: added, {VERDICTS[diagnosis.verdict][1].lower()}")
            else:
                print(f"{path.name}: already in the history")
    return 2 if failed else 0


def _print_fleet(fleet: Fleet, thresholds: Thresholds) -> None:
    for history in fleet.histories(thresholds):
        print(f"{history.kind} {history.id}: {len(history.flights)} flights")
        for trend in history.trends:
            print(f"  {trend.title}: {trend_text(trend)}")


def _fleet_show(arguments: argparse.Namespace) -> int:
    with open_fleet(arguments.db) as fleet:
        _print_fleet(fleet, load_thresholds(arguments.thresholds))
    return 0


def _fleet_report(arguments: argparse.Namespace) -> int:
    with open_fleet(arguments.db) as fleet:
        _write(arguments.html, render_fleet(fleet.histories(load_thresholds(arguments.thresholds))))
    return 0


def _demo(arguments: argparse.Namespace) -> int:
    folder: Path = arguments.folder
    folder.mkdir(parents=True, exist_ok=True)
    thresholds = load_thresholds()
    for path in write_demo_flights(folder):
        diagnosis = diagnose(read_log(path), thresholds)
        _write(path.with_suffix(".html"), render_flight(diagnosis, thresholds))
        _print_summary(diagnosis)
    with (
        tempfile.TemporaryDirectory() as logs,
        open_fleet(folder / "fleet.sqlite", create=True) as fleet,
    ):
        for path, airframe, battery in write_fleet_flights(Path(logs)):
            fleet.add(diagnose(read_log(path), thresholds), airframe, battery)
        _print_fleet(fleet, thresholds)
        _write(folder / "fleet.html", render_fleet(fleet.histories(thresholds)))
    print(f"Synthetic logs and reports are in {folder}")
    return 0


def _evaluate(arguments: argparse.Namespace) -> int:
    cases = make_cases(arguments.per_fault, arguments.healthy)
    print(f"Simulating and diagnosing {len(cases)} flights...", file=sys.stderr)
    text = to_markdown(score(run_cases(cases)))
    print(text)
    if arguments.output:
        _write(arguments.output, text)
    return 0

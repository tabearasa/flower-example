"""Command line: re-run attacks on recorded updates or print a stored report.

    python -m dichtheitspruefung show .flwr/audit/<run-id>/report.json
    python -m dichtheitspruefung attack .flwr/audit/<run-id>/client --task nwp_demo.task
"""

import argparse
import importlib
import json
from pathlib import Path

from dichtheitspruefung.records import load_records
from dichtheitspruefung.report import audit_nwp, format_report, ground_truth_of, write_report


def main() -> None:
    parser = argparse.ArgumentParser(prog="dichtheitspruefung", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    show = sub.add_parser("show", help="print a report.json")
    show.add_argument("report", type=Path)

    attack = sub.add_parser("attack", help="attack recorded updates (client/ or server/ dir)")
    attack.add_argument("records", type=Path)
    attack.add_argument("--task", required=True,
                        help="module with audit_target() and ground_truth(partition, n)")
    attack.add_argument("--noise-std", type=float, default=0.0,
                        help="local DP noise std, used for the magnitude cutoff")
    attack.add_argument("--out", type=Path, help="write the JSON report here")

    args = parser.parse_args()
    if args.command == "show":
        print(format_report(json.loads(args.report.read_text())))
        return

    task = importlib.import_module(args.task)
    records = load_records(args.records)
    if not records:
        parser.error(f"no recorded updates in {args.records}")
    report = audit_nwp(records, task.audit_target(),
                       lambda r: ground_truth_of(r, task.ground_truth),
                       run_config={"records": str(args.records)}, noise_std=args.noise_std)
    if args.out:
        write_report(report, args.out)
    print(format_report(report))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from . import Policy, group_library, record
from .rules import NEAR, STACK


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline precision-first photo grouping")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Read a library and publish a separate SQLite database")
    run.add_argument("library", type=Path)
    run.add_argument("database", type=Path)
    run.add_argument("--weights", type=Path, required=True)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--top-k", type=int, default=Policy.top_k)
    run.add_argument("--trips", type=Path, help="JSON map of relative paths to known trip labels")
    split = commands.add_parser("split_pair", help="Veto a pair on subsequent runs")
    split.add_argument("database", type=Path)
    split.add_argument("targets", nargs=2, help="Photo IDs or relative paths")
    merge = commands.add_parser("merge_groups", help="Force a fixed membership on subsequent runs")
    merge.add_argument("database", type=Path)
    merge.add_argument("targets", nargs="+", help="Group IDs, photo IDs or relative paths")
    merge.add_argument("--type", choices=[NEAR, STACK], required=True)
    args = parser.parse_args()
    if args.command == "run":
        trips = json.loads(args.trips.read_text(encoding="utf-8")) if args.trips else None
        groups = group_library(
            args.library,
            args.database,
            args.weights,
            device=args.device,
            policy=Policy(top_k=args.top_k),
            trips=trips,
            progress=lambda s: print(s, flush=True),
        )
        print(dict(Counter(f"{g.status}/{g.group_type}" for g in groups)))
    else:
        record(args.database, args.command, args.targets, getattr(args, "type", None))
        print("Override saved. Run grouping again to refresh predictions.")


if __name__ == "__main__":
    main()

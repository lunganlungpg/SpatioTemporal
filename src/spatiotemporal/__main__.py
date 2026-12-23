"""Command line: python -m spatiotemporal run 1a 2b --out results [--quick]."""

import argparse
import time

from . import SEED
from .examples import EXAMPLES, load


def main(argv=None):
    parser = argparse.ArgumentParser(prog="spatiotemporal", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="list the examples")
    run = sub.add_parser("run", help="run examples and print their tables")
    run.add_argument("examples", nargs="+", metavar="ID", help="example ids, or 'all'")
    run.add_argument("--quick", action="store_true", help="small sizes, for checking only")
    run.add_argument("--seed", type=int, default=SEED)
    run.add_argument("--out", help="folder for CSV tables and NPZ arrays")
    args = parser.parse_args(argv)

    if args.command == "list":
        for key, title in EXAMPLES.items():
            print(f"{key}  {title}")
        return
    names = list(EXAMPLES) if args.examples == ["all"] else [e.lower() for e in args.examples]
    unknown = [n for n in names if n not in EXAMPLES]
    if unknown:
        parser.error(f"unknown example(s): {', '.join(unknown)}")
    for name in names:
        module, start = load(name), time.time()
        result = module.run(seed=args.seed, **(module.QUICK if args.quick else {}))
        print(result, f"\n({time.time() - start:.0f} s)\n", flush=True)
        if args.out:
            result.save(args.out)


if __name__ == "__main__":
    main()

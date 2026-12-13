"""CLI entry point to populate git-ignored data/ directories on demand.

Usage:
    .venv/bin/python -m shared.data.fetch --all
    .venv/bin/python -m shared.data.fetch --domain insurance --domain timeseries
"""

from __future__ import annotations

import argparse

from shared.data.fetchers import FETCHERS


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Statistical Learning course datasets into data/.")
    parser.add_argument("--all", action="store_true", help="Populate all dataset domains.")
    parser.add_argument(
        "--domain",
        action="append",
        choices=sorted(FETCHERS.keys()),
        help="Specific domain(s) to populate.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing cached files.")
    args = parser.parse_args()

    domains = sorted(FETCHERS.keys()) if args.all else (args.domain or sorted(FETCHERS.keys()))
    for dom in domains:
        fetcher = FETCHERS[dom]
        files = fetcher.fetch(force=args.force)
        print(f"[{dom}] {len(files)}/{len(fetcher.filenames)} files ready in {fetcher.target_dir}")


if __name__ == "__main__":
    main()

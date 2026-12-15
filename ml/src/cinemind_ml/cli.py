from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from cinemind_ml.tmdb_fetcher import main as tmdb_fetcher_main


def main(argv: list[str] | None = None) -> int:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if effective_argv and effective_argv[0] == "fetch-tmdb":
        return tmdb_fetcher_main(effective_argv[1:])

    from cinemind_ml.config import load_prep_config
    from cinemind_ml.export import run_data_preparation_pipeline

    parser = argparse.ArgumentParser(
        description="Run CineMind offline MovieLens 25M data preparation (Task 3.3.5). Use 'fetch-tmdb' subcommand for offline TMDB acquisition."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "config" / "prep.example.yaml",
        help="Path to YAML preparation config.",
    )
    parser.add_argument(
        "--profile-memory",
        action="store_true",
        help="Enable Python tracemalloc profiling (disabled by default for large runs).",
    )
    args = parser.parse_args(effective_argv)

    config = load_prep_config(args.config)
    if args.profile_memory:
        config = replace(
            config,
            ingestion=replace(config.ingestion, profile_python_memory=True),
        )
    report = run_data_preparation_pipeline(config)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

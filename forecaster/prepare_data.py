"""Split the runs into train/valid/test (whole runs, seeded) and build the training cache.

Writes data/runs/splits/splits.csv, forecaster/cache/runs.npz and forecaster/outputs/excluded_runs.csv.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from forecasting.config import load_config
from forecasting.pipeline import prepare_data


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing split file")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    splits, excluded = prepare_data(config, overwrite=args.overwrite)
    print(f"Wrote {config['paths']['splits']} and {config['paths']['cache']}")
    print(splits["split"].value_counts().reindex(["train", "valid", "test"]).to_string())

    if len(excluded):
        print(f"\n{len(excluded)} run(s) left out:")
        print(excluded.groupby("reason")["run_id"].apply(lambda ids: ", ".join(map(str, ids))).to_string())


if __name__ == "__main__":
    main()

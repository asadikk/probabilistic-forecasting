"""Score the model against the physics baselines on the test runs.

Results go to forecaster/outputs/evaluation/.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from forecasting.config import load_config
from forecasting.pipeline import evaluate


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    summary = evaluate(load_config(args.config))
    columns = ["model", "regime", "min_ade_m", "min_fde_m", "top1_fde_m", "miss_rate", "brier_min_fde_m", "windows"]
    print(summary[columns].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

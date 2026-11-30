"""Train the forecaster. The epoch with the best validation loss is saved to forecaster/outputs/model.pt."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from forecasting.config import load_config
from forecasting.pipeline import train


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--device", default=None, help="cpu, mps or auto (default: training.device)")
    args = parser.parse_args(argv)

    config = load_config(args.config)

    if args.device:
        config["training"]["device"] = args.device

    summary = train(config)
    print(f"best epoch {summary['best_epoch']}: valid minADE {summary['valid_min_ade_m']:.2f} m, "
          f"minFDE {summary['valid_min_fde_m']:.2f} m")


if __name__ == "__main__":
    main()

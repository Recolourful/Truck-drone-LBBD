"""Run the shared main experiment analysis on Pudong inputs."""
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT.with_name("02_shangchuan") / "03_main_experiment/code"))
    from wind_value import main

    main(experiment_root=ROOT)

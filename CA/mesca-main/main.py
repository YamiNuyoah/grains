from __future__ import annotations

import argparse
from pathlib import Path

from core.mesca import MESCA


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a MESCA calculation from a JSON configuration file.",
    )
    parser.add_argument(
        "-c",
        "--config",
        default=Path("configs") / "calculation.json",
        type=Path,
        help="Path to the JSON calculation config.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        default=Path("temp"),
        type=Path,
        help="Directory where SRX result files are written.",
    )
    parser.add_argument(
        "-m",
        "--mode",
        default="srx",
        choices=("srx",),
        help="Calculation mode to run.",
    )
    parser.add_argument(
        "--initialize-only",
        action="store_true",
        help="Generate the initial CA model and create the solver without running SRX.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="After running, plot PNG previews for the latest saved NumPy outputs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    simulation = MESCA(args.config, args.output_dir, mode=args.mode)
    if args.initialize_only:
        simulation.initialize()
        print(f"Initial CA file: {simulation.initial_ca_file}")
        return 0

    result_file = simulation.run()
    print(f"Result file: {result_file}")
    if args.debug:
        debug_plot = simulation.plot_last_step_outputs()
        print(f"Debug plot: {debug_plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

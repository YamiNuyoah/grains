from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from core.damask_reader import damask_to_ca_from_config, load_damask_input_settings
from core.srx.srx_solver import SRX_SOLVER


class MESCA:
    def __init__(self, calculation_config: str | Path, output_dir: str | Path, mode: str = "srx"):
        self.calculation_config = Path(calculation_config)
        self.output_root = Path(output_dir)
        self.mode = mode.lower()

        if self.mode != "srx":
            raise ValueError(f"Unsupported MESCA mode: {mode}.")

        self.config_data = self._read_config()
        self.project_name = self._project_name()
        self.damask_settings = load_damask_input_settings(self.calculation_config)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.run_id = str(uuid4())
        self.output_dir = self.output_root / self.run_id
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.initial_ca_file = self._resolve_initial_ca_file()
        self.ca_domain = None
        self.srx_solver = None

    def _read_config(self) -> dict[str, Any]:
        with self.calculation_config.open("r", encoding="utf-8") as fp:
            return json.load(fp)

    def _project_name(self) -> str:
        project_name = self.config_data.get("project_name")
        if not project_name:
            project_name = self.calculation_config.stem
        return str(project_name)

    def _resolve_initial_ca_file(self) -> Path:
        return self.output_dir / f"{self.project_name}_initial_ca.dat"

    def initialize(self):
        if self.mode == "srx":
            self.ca_domain = damask_to_ca_from_config(
                self.calculation_config,
                output_file=self.initial_ca_file,
            )
            self.srx_solver = SRX_SOLVER(
                self.calculation_config,
                self.initial_ca_file,
                self.output_dir,
            )
        return self

    def run(self):
        if self.srx_solver is None:
            self.initialize()

        if self.mode == "srx":
            self.srx_solver.run()

            return self.srx_solver.get_result_file()

        raise ValueError(f"Unsupported MESCA mode: {self.mode}.")

    def plot_last_step_outputs(self):
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError("Debug plotting requires matplotlib.") from exc

        npy_files = list(self.output_dir.glob(f"{self.project_name}_step*_*.npy"))
        if not npy_files:
            return None

        step_pattern = re.compile(rf"{re.escape(self.project_name)}_step(\d+)_")
        latest_step = None
        for path in npy_files:
            match = step_pattern.search(path.name)
            if not match:
                continue
            step = int(match.group(1))
            if latest_step is None or step > latest_step:
                latest_step = step

        if latest_step is None:
            return None

        latest_files = sorted(self.output_dir.glob(f"{self.project_name}_step{latest_step:04d}_*.npy"))
        plot_data = []
        for npy_file in latest_files:
            values = np.load(npy_file)
            if values.ndim != 2:
                continue
            plot_data.append((npy_file.stem, values))

        if not plot_data:
            return None

        fig, axes = plt.subplots(1, len(plot_data), figsize=(6 * len(plot_data), 6), dpi=150)
        if len(plot_data) == 1:
            axes = [axes]

        for ax, (title, values) in zip(axes, plot_data):
            display_values = values
            imshow_kwargs = {
                "cmap": "viridis",
                "origin": "lower",
                "interpolation": "nearest",
            }
            if title.endswith("_N_GRAIN"):
                lower_limit = int(self.config_data["calculation_settings"]["srx_grain_start"])
                display_values = np.ma.masked_less(values, lower_limit)
                imshow_kwargs["vmin"] = lower_limit

            image = ax.imshow(display_values, **imshow_kwargs)
            ax.set_title(title)
            ax.set_xlabel("cell column")
            ax.set_ylabel("cell row")
            fig.colorbar(image, ax=ax)

        output_path = self.output_dir / "debug.png"
        fig.tight_layout()
        fig.savefig(output_path, bbox_inches="tight")
        plt.close(fig)

        return output_path


__all__ = ["MESCA"]

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from core.CAData import CAData


class MescaPost:
    def __init__(self, mesdb_file: str | Path):
        self.mesdb_file = Path(mesdb_file)
        self.ca_data = CAData()
        self.ca_data.readCAfile(str(self.mesdb_file))

    @property
    def last_step(self) -> int:
        return int(self.ca_data.laststep)

    @property
    def cell_shape(self) -> tuple[int, int]:
        return tuple(self.ca_data.CAInfo["DOMAIN_SHAPE"])

    @property
    def spacing(self) -> tuple[float, float, float]:
        cell_length = self.ca_data.CAInfo["CELL_LENGTH"]
        return (float(cell_length[0]), float(cell_length[1]), 1.0)

    def load_step(self, step: int | None = None) -> dict[str, np.ndarray]:
        if step is None:
            return self.ca_data.laststepstates
        self.ca_data.read_step_data(int(step))
        return self.ca_data.currentstepstates

    def to_pyvista(
        self,
        *,
        step: int | None = None,
        active_scalars: str | None = None,
        include_states: list[str] | tuple[str, ...] | None = None,
    ) -> Any:
        try:
            import pyvista as pv
        except ImportError as exc:
            raise ImportError("MESCA mesdb visualization requires pyvista.") from exc

        states = self.load_step(step)
        rows, cols = self.cell_shape
        grid = pv.ImageData(
            dimensions=(cols + 1, rows + 1, 2),
            spacing=self.spacing,
            origin=(0.0, 0.0, 0.0),
        )

        state_names = include_states if include_states is not None else sorted(states)
        for state_name in state_names:
            if state_name not in states:
                continue
            values = np.asarray(states[state_name])
            if values.shape != self.cell_shape:
                continue
            grid.cell_data[state_name] = values.reshape(-1, order="C")

        scalar_name = active_scalars or (state_names[0] if state_names else None)
        if scalar_name in grid.cell_data:
            try:
                grid.cell_data.active_scalars_name = scalar_name
            except AttributeError:
                pass

        return grid

    def plot(
        self,
        field: str,
        *,
        step: int | None = None,
        show_edges: bool = False,
        cmap: str | None = None,
        notebook: bool | None = None,
        off_screen: bool | None = None,
        screenshot: str | Path | None = None,
        return_plotter: bool = False,
        **add_mesh_kwargs: Any,
    ) -> Any:
        try:
            import pyvista as pv
        except ImportError as exc:
            raise ImportError("MESCA mesdb visualization requires pyvista.") from exc

        grid = self.to_pyvista(step=step, active_scalars=field)
        if field not in grid.cell_data:
            available = ", ".join(grid.cell_data.keys())
            raise KeyError(f"Field {field!r} is not available. Fields: {available}")

        values = np.asarray(grid.cell_data[field])
        categories = np.issubdtype(values.dtype, np.integer)

        plotter = pv.Plotter(notebook=notebook, off_screen=off_screen)
        mesh_kwargs = {
            "scalars": field,
            "show_edges": show_edges,
            "cmap": cmap,
            "categories": categories,
        }
        mesh_kwargs.update(add_mesh_kwargs)
        plotter.add_mesh(grid, **mesh_kwargs)
        plotter.add_axes()
        plotter.view_xy()

        if return_plotter:
            return plotter

        screenshot_path = str(screenshot) if screenshot is not None else None
        return plotter.show(screenshot=screenshot_path)


def plot_mesdb(
    mesdb_file: str | Path,
    field: str,
    *,
    step: int | None = None,
    **kwargs: Any,
) -> Any:
    return MescaPost(mesdb_file).plot(field, step=step, **kwargs)


__all__ = ["MescaPost", "plot_mesdb"]

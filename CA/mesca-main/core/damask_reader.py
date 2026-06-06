"""Utilities for DAMASK model input and result files.

The main input produced by the current reconstruction workflow is a labelled
regular grid stored as ``labels.npy`` plus a JSON file describing the pixel
size.  DAMASK can consume that grid through VTK image data (``.vti``), while
post-processing often needs the same geometry to map result arrays back onto
the original image cells.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from xml.etree import ElementTree as ET

import numpy as np


ArrayLike = np.ndarray | Iterable[float] | Iterable[int]
DEFAULT_DEFORMATION_ENERGY_NAME = "stored_energy"
DEFAULT_DEFORMATION_ENERGY_PATH = Path("test") / "damask_result" / "E_store_proxy_raw.npy"
DEFAULT_MOLAR_VOLUME_M3_PER_MOL = 7.09e-6
DEFAULT_ORIENTATION_NAME = "orientation"
DEFAULT_DAMASK_INPUT_CONFIG: dict[str, Any] = {
    "labels_file": str(Path("test") / "damask_model" / "labels.npy"),
    "pixel_size_file": str(Path("test") / "damask_model" / "pixel_size.json"),
    "pixel_size_key": "um_per_pixel",
    "origin": [0.0, 0.0, 0.0],
    "deformation_energy": {
        "enabled": True,
        "file": str(DEFAULT_DEFORMATION_ENERGY_PATH),
        "field_name": DEFAULT_DEFORMATION_ENERGY_NAME,
        "molar_volume_m3_per_mol": DEFAULT_MOLAR_VOLUME_M3_PER_MOL,
        "convert_to_j_per_mol": True,
    },
    "orientation": {
        "generate": True,
        "field_name": DEFAULT_ORIENTATION_NAME,
        "low": 0.0,
        "high": 360.0,
        "seed": None,
    },
    "ca_conversion": {
        "phase": None,
        "include_results": True,
        "update_grain_boundaries": True,
        "output_file": str(Path("test") / "damask_result" / "test_ca_data.dat"),
    },
}


@dataclass
class DamaskGrid:
    """Regular DAMASK grid model and result container.

    Parameters
    ----------
    labels:
        Integer material/grain labels for each pixel/cell.  Two-dimensional
        arrays are treated as one-cell-thick 3D grids because VTK image data is
        defined in x, y, z.
    pixel_size:
        Cell edge length.  By convention the bundled JSON stores this value in
        micrometers as ``um_per_pixel``.
    pixel_size_unit:
        Unit label used for metadata only.
    origin:
        Physical coordinate of the grid origin.
    """

    labels: np.ndarray
    pixel_size: float
    pixel_size_unit: str = "um"
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    results: dict[str, np.ndarray] = field(default_factory=dict)
    result_units: dict[str, str] = field(default_factory=dict)
    label_orientations: dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.labels = np.asarray(self.labels)
        if self.labels.ndim not in (2, 3):
            raise ValueError("DAMASK labels must be a 2D or 3D numpy array.")
        if self.pixel_size <= 0:
            raise ValueError("pixel_size must be greater than zero.")
        if len(self.origin) != 3:
            raise ValueError("origin must contain exactly three coordinates.")

        if not np.issubdtype(self.labels.dtype, np.integer):
            self.labels = self.labels.astype(np.int32)

    @classmethod
    def from_files(
        cls,
        labels_file: str | Path,
        pixel_size_file: str | Path,
        *,
        pixel_size_key: str = "um_per_pixel",
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> "DamaskGrid":
        """Load a DAMASK grid from ``labels.npy`` and pixel-size JSON."""

        labels_path = Path(labels_file)
        pixel_size_path = Path(pixel_size_file)

        labels = np.load(labels_path)
        with pixel_size_path.open("r", encoding="utf-8") as fp:
            pixel_size_data = json.load(fp)

        if pixel_size_key not in pixel_size_data:
            keys = ", ".join(sorted(pixel_size_data))
            raise KeyError(
                f"Pixel-size key {pixel_size_key!r} was not found in "
                f"{pixel_size_path}. Available keys: {keys}"
            )

        unit = "um" if pixel_size_key.startswith("um_") else ""
        return cls(
            labels=labels,
            pixel_size=float(pixel_size_data[pixel_size_key]),
            pixel_size_unit=unit,
            origin=origin,
        )

    @classmethod
    def from_config(cls, config_file: str | Path) -> "DamaskGrid":
        """Load a DAMASK grid and configured initial CA fields from JSON."""

        settings = load_damask_input_settings(config_file)
        model = cls.from_files(
            settings["labels_file"],
            settings["pixel_size_file"],
            pixel_size_key=settings["pixel_size_key"],
            origin=tuple(float(value) for value in settings["origin"]),
        )

        energy_settings = settings["deformation_energy"]
        if energy_settings.get("enabled", True):
            model.load_deformation_energy(
                energy_settings["file"],
                field_name=energy_settings.get("field_name", DEFAULT_DEFORMATION_ENERGY_NAME),
                molar_volume_m3_per_mol=float(
                    energy_settings.get("molar_volume_m3_per_mol", DEFAULT_MOLAR_VOLUME_M3_PER_MOL)
                ),
                convert_to_j_per_mol=bool(energy_settings.get("convert_to_j_per_mol", True)),
            )

        orientation_settings = settings["orientation"]
        if orientation_settings.get("generate", False):
            model.generate_random_orientation(
                field_name=orientation_settings.get("field_name", DEFAULT_ORIENTATION_NAME),
                low=float(orientation_settings.get("low", 0.0)),
                high=float(orientation_settings.get("high", 360.0)),
                seed=orientation_settings.get("seed"),
            )

        return model

    @property
    def is_2d(self) -> bool:
        """Whether the source label grid was two-dimensional."""

        return self.labels.ndim == 2

    @property
    def cell_shape(self) -> tuple[int, int, int]:
        """Number of cells in DAMASK/VTK x, y, z order."""

        if self.labels.ndim == 2:
            rows, cols = self.labels.shape
            return (cols, rows, 1)

        planes, rows, cols = self.labels.shape
        return (cols, rows, planes)

    @property
    def image_shape(self) -> tuple[int, ...]:
        """Original numpy label-grid shape."""

        return self.labels.shape

    @property
    def cell_count(self) -> int:
        """Total number of grid cells."""

        return int(self.labels.size)

    @property
    def size(self) -> tuple[float, float, float]:
        """Physical grid size in x, y, z order."""

        return tuple(axis_count * self.pixel_size for axis_count in self.cell_shape)

    @property
    def spacing(self) -> tuple[float, float, float]:
        """Voxel spacing in x, y, z order."""

        return (self.pixel_size, self.pixel_size, self.pixel_size)

    @property
    def unique_labels(self) -> np.ndarray:
        """Sorted unique labels present in the grid."""

        return np.unique(self.labels)

    def cell_centers(self) -> np.ndarray:
        """Return cell center coordinates with shape ``labels.shape + (3,)``."""

        x_count, y_count, z_count = self.cell_shape
        x = self.origin[0] + (np.arange(x_count, dtype=float) + 0.5) * self.pixel_size
        y = self.origin[1] + (np.arange(y_count, dtype=float) + 0.5) * self.pixel_size
        z = self.origin[2] + (np.arange(z_count, dtype=float) + 0.5) * self.pixel_size

        if self.labels.ndim == 2:
            yy, xx = np.meshgrid(y, x, indexing="ij")
            zz = np.full_like(xx, z[0], dtype=float)
            return np.stack((xx, yy, zz), axis=-1)

        zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
        return np.stack((xx, yy, zz), axis=-1)

    def flatten_cell_data(self, data: ArrayLike) -> np.ndarray:
        """Flatten cell data in VTK x-fastest order.

        The input may already be flat or may match the original label shape.
        """

        array = np.asarray(data)
        if array.shape == self.labels.shape:
            return array.reshape(-1, order="C")
        if array.shape[: self.labels.ndim] == self.labels.shape:
            return array.reshape((self.cell_count, *array.shape[self.labels.ndim :]), order="C")
        if array.shape[0] == self.cell_count:
            return array
        raise ValueError(
            "Cell data must be flat with one value per cell or shaped like "
            f"labels {self.labels.shape}; got {array.shape}."
        )

    def result_as_grid(self, name: str) -> np.ndarray:
        """Return a named flat result reshaped to the source label grid."""

        if name not in self.results:
            raise KeyError(f"Result {name!r} has not been loaded.")
        array = np.asarray(self.results[name])
        if array.shape[: self.labels.ndim] == self.labels.shape:
            return array
        if array.shape[0] != self.cell_count:
            raise ValueError(
                f"Result {name!r} has {array.shape[0]} cells, expected {self.cell_count}."
            )
        return array.reshape(self.labels.shape + array.shape[1:], order="C")

    def add_result(self, name: str, values: ArrayLike) -> np.ndarray:
        """Attach a result array after validating it against the grid."""

        array = np.asarray(values)
        if array.shape[: self.labels.ndim] == self.labels.shape:
            validated = array
        elif array.shape[0] == self.cell_count:
            validated = array
        else:
            raise ValueError(
                f"Result {name!r} does not match grid shape {self.labels.shape} "
                f"or cell count {self.cell_count}; got {array.shape}."
            )
        self.results[name] = validated
        return validated

    def load_results(self, result_file: str | Path, datasets: Iterable[str] | None = None) -> dict[str, np.ndarray]:
        """Load DAMASK/calculation result arrays.

        Supported lightweight formats are ``.npy``, ``.npz`` and JSON.  HDF5
        based DAMASK output (``.hdf5``, ``.h5``, ``.dadf5``) is supported when
        the optional ``h5py`` package is installed.
        """

        path = Path(result_file)
        suffix = path.suffix.lower()
        requested = set(datasets) if datasets is not None else None

        if suffix == ".npy":
            name = path.stem
            if requested is None or name in requested:
                self.add_result(name, np.load(path))
        elif suffix == ".npz":
            with np.load(path) as data:
                for name in data.files:
                    if requested is None or name in requested:
                        self.add_result(name, data[name])
        elif suffix == ".json":
            with path.open("r", encoding="utf-8") as fp:
                data = json.load(fp)
            for name, values in data.items():
                if requested is None or name in requested:
                    self.add_result(name, values)
        elif suffix in {".hdf5", ".h5", ".dadf5"}:
            self._load_hdf5_results(path, requested)
        else:
            raise ValueError(f"Unsupported result file format: {path.suffix}")

        return self.results

    def load_deformation_energy(
        self,
        filepath: str | Path = DEFAULT_DEFORMATION_ENERGY_PATH,
        *,
        field_name: str = DEFAULT_DEFORMATION_ENERGY_NAME,
        molar_volume_m3_per_mol: float = DEFAULT_MOLAR_VOLUME_M3_PER_MOL,
        convert_to_j_per_mol: bool = True,
        reshape: bool = True,
    ) -> np.ndarray:
        """Load stored deformation energy from a DAMASK result array.

        The bundled DAMASK test result is ``E_store_proxy_raw.npy``.  Its values
        are expected to contain one scalar per model cell in Pa.  Since
        ``Pa == J/m^3``, values are converted to ``J/mol`` by multiplying by the
        material molar volume.
        """

        if molar_volume_m3_per_mol <= 0:
            raise ValueError("molar_volume_m3_per_mol must be greater than zero.")

        values = np.load(Path(filepath))
        if convert_to_j_per_mol:
            values = values * molar_volume_m3_per_mol
            self.result_units[field_name] = "J/mol"
        else:
            self.result_units[field_name] = "Pa"

        self.add_result(field_name, values)
        return self.result_as_grid(field_name) if reshape else self.results[field_name]

    def generate_random_orientation(
        self,
        *,
        field_name: str = DEFAULT_ORIENTATION_NAME,
        low: float = 0.0,
        high: float = 360.0,
        seed: int | None = None,
        dtype: np.dtype | type = np.float32,
        reshape: bool = True,
    ) -> np.ndarray:
        """Generate random orientation values from model labels.

        Each unique label receives one random orientation value between ``low``
        and ``high`` degrees.  Every cell with the same label gets the same
        orientation, so the result follows the labelled microstructure.
        """

        if high < low:
            raise ValueError("high must be greater than or equal to low.")

        rng = np.random.default_rng(seed)
        labels = self.labels
        orientations = np.empty(labels.shape, dtype=dtype)
        label_orientations: dict[int, float] = {}

        for label in self.unique_labels:
            orientation = float(rng.uniform(low, high))
            label_key = int(label)
            label_orientations[label_key] = orientation
            orientations[labels == label] = orientation

        self.label_orientations = label_orientations
        self.add_result(field_name, orientations)
        return self.result_as_grid(field_name) if reshape else self.results[field_name]

    def damask_to_ca(
        self,
        *,
        phase: int | None = None,
        include_results: bool = True,
        result_state_map: dict[str, str] | None = None,
        update_grain_boundaries: bool = True,
        output_file: str | Path | None = None,
    ) -> Any:
        """Convert this DAMASK grid to the legacy CA domain/data model.

        The legacy CA implementation is two-dimensional.  A 2D DAMASK label
        grid is accepted directly; a 3D grid is accepted only when it has one
        z-plane.
        """

        try:
            from .CAData import CAData, CADomain
            from .general_functions import updateGB_NPBC
        except ImportError:
            from CAData import CAData, CADomain
            from general_functions import updateGB_NPBC

        from state_constants import (
            C_PT_FERRITE,
            N_CELL_ENERGY,
            N_GRAIN,
            N_ORIENTATION,
            N_PHASE,
            N_PIXEL_COLOR_GREY,
            N_PT_GB,
            N_STRAIN_ENERGY,
        )

        labels = self._ca_labels_2d()
        rows, cols = labels.shape
        cell_size = float(self.pixel_size)
        ca_phase = C_PT_FERRITE if phase is None else int(phase)

        ca_domain = CADomain(
            [self.origin[0], self.origin[1]],
            [self.origin[0] + cols * cell_size, self.origin[1] + rows * cell_size],
            cell_size,
        )
        ca_domain.generate_nodes_elements()
        ca_domain.currentStates = {
            N_PHASE: np.full(ca_domain.cellshape, ca_phase, dtype=np.int8),
            N_PT_GB: np.zeros(ca_domain.cellshape, dtype=np.int32),
            N_GRAIN: labels.astype(np.int32),
        }

        default_state_map = {
            DEFAULT_DEFORMATION_ENERGY_NAME: N_STRAIN_ENERGY,
            DEFAULT_ORIENTATION_NAME: N_ORIENTATION,
        }
        if result_state_map:
            default_state_map.update(result_state_map)

        if include_results:
            for result_name in sorted(self.results):
                ca_state_name = default_state_map.get(result_name, result_name)
                ca_domain.currentStates[ca_state_name] = self._ca_result_2d(result_name)

            if (
                DEFAULT_DEFORMATION_ENERGY_NAME in self.results
                and N_STRAIN_ENERGY in ca_domain.currentStates
                and N_CELL_ENERGY not in ca_domain.currentStates
            ):
                ca_domain.currentStates[N_CELL_ENERGY] = ca_domain.currentStates[N_STRAIN_ENERGY].copy()

        if update_grain_boundaries:
            updateGB_NPBC(ca_domain)

        ca_domain.writeCAInfoblock()
        ca_domain.writeModelblock()

        ca_data = CAData()
        ca_data.defineCAInfo(ca_domain.CAInfoblockdata)
        ca_data.defineModelData(ca_domain.modelblockdata)
        ca_data.defineLaststepstates(ca_domain.currentStates)
        ca_domain.CAData = ca_data

        if output_file is not None:
            ca_domain.CAData.writeToFile(str(output_file))

        return ca_domain

    def plot_ca_state(
        self,
        ca_source: Any,
        state_name: str,
        *,
        step: int | None = None,
        cmap: str = "viridis",
        colorbar: bool = True,
        title: str | None = None,
        show: bool = True,
        save_path: str | Path | None = None,
        ax: Any = None,
        **imshow_kwargs: Any,
    ) -> Any:
        """Plot a CA state from a ``CADomain`` or ``CAData`` object."""

        return plot_ca_state(
            ca_source,
            state_name,
            step=step,
            cmap=cmap,
            colorbar=colorbar,
            title=title,
            show=show,
            save_path=save_path,
            ax=ax,
            **imshow_kwargs,
        )

    def write_vti(
        self,
        filepath: str | Path,
        *,
        label_name: str = "material",
        extra_cell_data: dict[str, ArrayLike] | None = None,
    ) -> Path:
        """Write the grid as an ASCII VTK image-data file.

        The file is intentionally ASCII because it is easy to inspect and avoids
        an additional VTK dependency for this small preprocessing step.
        """

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        cell_data = {label_name: self.labels}
        if extra_cell_data:
            cell_data.update(extra_cell_data)

        x_count, y_count, z_count = self.cell_shape
        extent = f"0 {x_count} 0 {y_count} 0 {z_count}"
        origin = self._format_tuple(self.origin)
        spacing = self._format_tuple(self.spacing)

        vtk_file = ET.Element(
            "VTKFile",
            attrib={
                "type": "ImageData",
                "version": "0.1",
                "byte_order": "LittleEndian",
            },
        )
        image_data = ET.SubElement(
            vtk_file,
            "ImageData",
            attrib={
                "WholeExtent": extent,
                "Origin": origin,
                "Spacing": spacing,
            },
        )
        piece = ET.SubElement(image_data, "Piece", attrib={"Extent": extent})
        point_data = ET.SubElement(piece, "PointData")
        point_data.text = "\n      "
        vtk_cell_data = ET.SubElement(piece, "CellData", attrib={"Scalars": label_name})

        for name, values in cell_data.items():
            flat = self.flatten_cell_data(values)
            data_array = ET.SubElement(
                vtk_cell_data,
                "DataArray",
                attrib=self._vtk_data_array_attrib(name, flat),
            )
            data_array.text = self._format_array(flat)

        tree = ET.ElementTree(vtk_file)
        ET.indent(tree, space="  ")
        tree.write(path, encoding="utf-8", xml_declaration=True)
        return path

    def to_pyvista(
        self,
        *,
        label_name: str = "material",
        include_results: bool = True,
        extra_cell_data: dict[str, ArrayLike] | None = None,
        active_scalars: str | None = None,
    ) -> Any:
        """Build a ``pyvista.ImageData`` object for visualization.

        PyVista is an optional dependency.  Install it only in environments
        where interactive or off-screen visualization is needed.
        """

        try:
            import pyvista as pv
        except ImportError as exc:
            raise ImportError(
                "DAMASK visualization requires the optional pyvista package."
            ) from exc

        dimensions = tuple(axis_count + 1 for axis_count in self.cell_shape)
        grid = pv.ImageData(
            dimensions=dimensions,
            spacing=self.spacing,
            origin=self.origin,
        )

        cell_data: dict[str, ArrayLike] = {label_name: self.labels}
        if include_results:
            cell_data.update(self.results)
        if extra_cell_data:
            cell_data.update(extra_cell_data)

        for name, values in cell_data.items():
            grid.cell_data[name] = self.flatten_cell_data(values)

        scalar_name = active_scalars or label_name
        if scalar_name in grid.cell_data:
            try:
                grid.cell_data.active_scalars_name = scalar_name
            except AttributeError:
                pass
        return grid

    def plot(
        self,
        field: str = "material",
        *,
        label_name: str = "material",
        include_results: bool = True,
        extra_cell_data: dict[str, ArrayLike] | None = None,
        show_edges: bool = False,
        cmap: str | None = None,
        categorical: bool | None = None,
        notebook: bool | None = None,
        off_screen: bool | None = None,
        screenshot: str | Path | None = None,
        return_plotter: bool = False,
        **add_mesh_kwargs: Any,
    ) -> Any:
        """Visualize labels or result fields with PyVista.

        Parameters
        ----------
        field:
            Cell-data field to display.  The default ``material`` maps to the
            source label grid.
        return_plotter:
            When true, return the configured ``pyvista.Plotter`` before calling
            ``show`` so callers can add custom actors or camera settings.
        **add_mesh_kwargs:
            Extra keyword arguments passed to ``Plotter.add_mesh``.
        """

        try:
            import pyvista as pv
        except ImportError as exc:
            raise ImportError(
                "DAMASK visualization requires the optional pyvista package."
            ) from exc

        grid = self.to_pyvista(
            label_name=label_name,
            include_results=include_results,
            extra_cell_data=extra_cell_data,
            active_scalars=field,
        )
        if field not in grid.cell_data:
            available = ", ".join(grid.cell_data.keys())
            raise KeyError(f"Field {field!r} is not available. Fields: {available}")

        field_values = np.asarray(grid.cell_data[field])
        use_categories = (
            np.issubdtype(field_values.dtype, np.integer)
            if categorical is None
            else categorical
        )

        plotter = pv.Plotter(notebook=notebook, off_screen=off_screen)
        mesh_kwargs = {
            "scalars": field,
            "show_edges": show_edges,
            "cmap": cmap,
            "categories": use_categories,
        }
        mesh_kwargs.update(add_mesh_kwargs)
        plotter.add_mesh(grid, **mesh_kwargs)
        plotter.add_axes()

        if self.is_2d:
            plotter.view_xy()

        if return_plotter:
            return plotter

        screenshot_path = str(screenshot) if screenshot is not None else None
        return plotter.show(screenshot=screenshot_path)

    def summary(self) -> dict[str, Any]:
        """Return model metadata useful for logging and tests."""

        return {
            "image_shape": self.image_shape,
            "cell_shape_xyz": self.cell_shape,
            "cell_count": self.cell_count,
            "pixel_size": self.pixel_size,
            "pixel_size_unit": self.pixel_size_unit,
            "size": self.size,
            "label_count": int(self.unique_labels.size),
            "result_names": sorted(self.results),
            "result_units": dict(sorted(self.result_units.items())),
        }

    def _load_hdf5_results(self, path: Path, requested: set[str] | None) -> None:
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                "Reading DAMASK HDF5/DADF5 results requires the optional h5py package."
            ) from exc

        with h5py.File(path, "r") as h5file:
            for dataset_path, dataset in self._iter_hdf5_datasets(h5file):
                name = dataset_path.strip("/").replace("/", ".")
                short_name = dataset_path.rsplit("/", 1)[-1]
                if requested is not None and name not in requested and short_name not in requested:
                    continue
                values = dataset[()]
                if self._looks_like_cell_result(values):
                    result_name = short_name if short_name not in self.results else name
                    self.add_result(result_name, values)

    def _iter_hdf5_datasets(self, group: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
        try:
            import h5py
        except ImportError:
            return

        for key, value in group.items():
            item_path = f"{prefix}/{key}"
            if isinstance(value, h5py.Dataset):
                yield item_path, value
            elif isinstance(value, h5py.Group):
                yield from self._iter_hdf5_datasets(value, item_path)

    def _looks_like_cell_result(self, values: np.ndarray) -> bool:
        array = np.asarray(values)
        return bool(
            array.shape[: self.labels.ndim] == self.labels.shape
            or (array.ndim > 0 and array.shape[0] == self.cell_count)
        )

    def _ca_labels_2d(self) -> np.ndarray:
        if self.labels.ndim == 2:
            return self.labels
        if self.labels.shape[0] == 1:
            return self.labels[0]
        raise ValueError("Legacy CA conversion only supports 2D grids or one z-plane.")

    def _ca_result_2d(self, name: str) -> np.ndarray:
        values = self.result_as_grid(name)
        if values.ndim == 2:
            return np.asarray(values)
        if values.ndim == 3 and self.labels.ndim == 3 and values.shape[0] == 1:
            return np.asarray(values[0])
        raise ValueError(
            f"Result {name!r} must be scalar 2D cell data for legacy CA conversion; "
            f"got shape {values.shape}."
        )

    @staticmethod
    def _format_tuple(values: Iterable[float]) -> str:
        return " ".join(f"{value:.12g}" for value in values)

    @staticmethod
    def _format_array(values: np.ndarray) -> str:
        array = np.asarray(values)
        if array.ndim == 1:
            return " ".join(str(value.item() if hasattr(value, "item") else value) for value in array)
        rows = array.reshape((array.shape[0], -1))
        return "\n".join(
            " ".join(str(value.item() if hasattr(value, "item") else value) for value in row)
            for row in rows
        )

    @staticmethod
    def _vtk_data_array_attrib(name: str, values: np.ndarray) -> dict[str, str]:
        array = np.asarray(values)
        if np.issubdtype(array.dtype, np.integer):
            vtk_type = "Int64" if array.dtype.itemsize > 4 else "Int32"
        elif np.issubdtype(array.dtype, np.floating):
            vtk_type = "Float64" if array.dtype.itemsize > 4 else "Float32"
        else:
            raise TypeError(f"Unsupported VTK cell-data dtype for {name!r}: {array.dtype}")

        attrib = {"Name": name, "type": vtk_type, "format": "ascii"}
        if array.ndim > 1:
            attrib["NumberOfComponents"] = str(int(np.prod(array.shape[1:])))
        return attrib


class DamaskReader(DamaskGrid):
    """Backward-compatible class name for DAMASK grid processing."""


def load_damask_input_settings(config_file: str | Path) -> dict[str, Any]:
    """Read and normalize the ``damask_input`` section from a calculation config."""

    path = Path(config_file)
    with path.open("r", encoding="utf-8") as fp:
        config_data = json.load(fp)

    settings = dict(DEFAULT_DAMASK_INPUT_CONFIG)
    user_settings = config_data.get("damask_input", {})
    if not isinstance(user_settings, dict):
        raise ValueError("'damask_input' must be a JSON object.")

    for key, value in user_settings.items():
        if isinstance(value, dict) and isinstance(settings.get(key), dict):
            nested = dict(settings[key])
            nested.update(value)
            settings[key] = nested
        else:
            settings[key] = value

    required_paths = ("labels_file", "pixel_size_file")
    for key in required_paths:
        if not settings.get(key):
            raise ValueError(f"'damask_input.{key}' is required.")

    origin = settings.get("origin", [0.0, 0.0, 0.0])
    if len(origin) != 3:
        raise ValueError("'damask_input.origin' must contain exactly three coordinates.")
    settings["origin"] = origin

    return settings


def damask_to_ca_from_config(config_file: str | Path, output_file: str | Path | None = None) -> Any:
    """Generate initial CA data from ``damask_input`` in a calculation config."""

    settings = load_damask_input_settings(config_file)
    model = DamaskReader.from_config(config_file)
    conversion_settings = settings["ca_conversion"]
    return model.damask_to_ca(
        phase=conversion_settings.get("phase"),
        include_results=bool(conversion_settings.get("include_results", True)),
        update_grain_boundaries=bool(conversion_settings.get("update_grain_boundaries", True)),
        output_file=output_file or conversion_settings.get("output_file"),
    )


def damask_to_ca(
    labels_file: str | Path,
    pixel_size_file: str | Path,
    *,
    result_files: dict[str, str | Path] | None = None,
    generate_orientation: bool = False,
    orientation_seed: int | None = None,
    output_file: str | Path | None = None,
    **kwargs: Any,
) -> Any:
    """Convenience wrapper that loads a DAMASK model and converts it to CA."""

    model = DamaskReader.from_files(labels_file, pixel_size_file)

    if result_files:
        for result_name, result_path in result_files.items():
            if result_name == DEFAULT_DEFORMATION_ENERGY_NAME:
                model.load_deformation_energy(result_path)
            else:
                model.add_result(result_name, np.load(Path(result_path)))

    if generate_orientation and DEFAULT_ORIENTATION_NAME not in model.results:
        model.generate_random_orientation(seed=orientation_seed)

    return model.damask_to_ca(output_file=output_file, **kwargs)


def plot_ca_state(
    ca_source: Any,
    state_name: str,
    *,
    step: int | None = None,
    cmap: str = "viridis",
    colorbar: bool = True,
    title: str | None = None,
    show: bool = True,
    save_path: str | Path | None = None,
    ax: Any = None,
    **imshow_kwargs: Any,
) -> Any:
    """Plot a named state from legacy ``CADomain`` or ``CAData``.

    ``CADomain`` instances use ``currentStates``.  ``CAData`` instances use
    ``currentstepstates`` when ``step`` is provided, otherwise ``laststepstates``.
    """

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Plotting CA states requires matplotlib.") from exc

    states = _ca_states_from_source(ca_source, step)
    if state_name not in states:
        available = ", ".join(sorted(states))
        raise KeyError(f"CA state {state_name!r} is not available. States: {available}")

    values = np.asarray(states[state_name])
    if values.ndim != 2:
        raise ValueError(f"CA state {state_name!r} must be 2D for plotting; got {values.shape}.")

    if ax is None:
        _, ax = plt.subplots()

    image = ax.imshow(values, cmap=cmap, origin="lower", **imshow_kwargs)
    ax.set_title(title or state_name)
    ax.set_xlabel("cell column")
    ax.set_ylabel("cell row")

    if colorbar:
        ax.figure.colorbar(image, ax=ax)

    if save_path is not None:
        ax.figure.savefig(save_path, bbox_inches="tight")

    if show:
        plt.show()

    return ax


def _ca_states_from_source(ca_source: Any, step: int | None = None) -> dict[str, np.ndarray]:
    if hasattr(ca_source, "currentStates") and ca_source.currentStates is not None:
        return ca_source.currentStates

    if step is not None:
        if not hasattr(ca_source, "read_step_data"):
            raise TypeError("step can only be used with a CAData-like object.")
        ca_source.read_step_data(step)
        states = getattr(ca_source, "currentstepstates", None)
    else:
        states = getattr(ca_source, "laststepstates", None)

    if states is None:
        raise ValueError("No CA states are available on the provided object.")
    return states


if __name__ == "__main__":
    patha = Path(r"E:\work\4.pycharm_projects\mesca2026\mesca\test")
    result_file = r"E:\work\4.pycharm_projects\mesca2026\mesca\test\damask_result\E_store_proxy_raw.npy"
    output_file = r"E:\work\4.pycharm_projects\mesca2026\mesca\test\damask_result\test_ca_data.dat"
    model = DamaskReader.from_files(
        patha / "damask_model" / "labels.npy",
        patha / "damask_model" / "pixel_size.json",
    )

    model.generate_random_orientation()
    model.load_deformation_energy(result_file)
    ca_domain = model.damask_to_ca(output_file=output_file)
    plot_ca_state(ca_domain.CAData, "N_STRAIN_ENERGY")



    #print(model.summary())

    #model.plot(DEFAULT_ORIENTATION_NAME, show_edges=False)

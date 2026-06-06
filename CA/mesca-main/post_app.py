from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TimeStep:
    step: int
    time: float
    srx_fraction: float | None = None


def find_mesdb_files(output_dir: str | Path) -> list[Path]:
    """Return mesdb files below an output directory in display-stable order."""
    directory = Path(output_dir)
    if not directory.exists() or not directory.is_dir():
        return []
    return sorted(path for path in directory.rglob("*.mesdb") if path.is_file())


def find_time_file(mesdb_file: str | Path) -> Path | None:
    """Find the solver step-time sidecar for a mesdb file."""
    path = Path(mesdb_file)
    candidates = [
        path.with_name(f"{path.stem}_time.txt"),
        path.with_name("time.txt"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(path.parent.glob("*_time.txt"))
    return matches[0] if matches else None


def read_time_steps(time_file: str | Path) -> list[TimeStep]:
    """Read step, time, and optional total SRX fraction columns."""
    rows: list[TimeStep] = []
    path = Path(time_file)
    if not path.exists():
        return rows

    with path.open("r", encoding="utf-8") as inputf:
        for line_number, line in enumerate(inputf, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            parts = stripped.split()
            if len(parts) < 2:
                raise ValueError(f"Invalid time row in {path} at line {line_number}: {stripped!r}")

            fraction = float(parts[2]) if len(parts) > 2 else None
            rows.append(TimeStep(step=int(parts[0]), time=float(parts[1]), srx_fraction=fraction))

    return rows


def _load_qt_binding() -> tuple[Any, Any]:
    errors: list[str] = []
    for module_name in ("PyQt6", "PyQt5", "PySide6"):
        try:
            if module_name == "PyQt6":
                from PyQt6 import QtCore, QtWidgets
            elif module_name == "PyQt5":
                from PyQt5 import QtCore, QtWidgets
            else:
                from PySide6 import QtCore, QtWidgets
            return QtCore, QtWidgets
        except ImportError as exc:
            errors.append(f"{module_name}: {exc}")

    detail = "\n".join(errors)
    raise ImportError(
        "post_app.py requires a Qt binding. Install PyQt6, PyQt5, or PySide6.\n"
        f"Import attempts:\n{detail}"
    )


def _load_qt_interactor() -> Any:
    try:
        from pyvistaqt import QtInteractor
    except ImportError as exc:
        raise ImportError(
            "post_app.py requires pyvistaqt for embedded PyVista rendering. "
            "Install pyvista and pyvistaqt."
        ) from exc
    return QtInteractor


def _time_label(row: TimeStep) -> str:
    if row.srx_fraction is None:
        return f"step {row.step:07d} | t={row.time:g}"
    return f"step {row.step:07d} | t={row.time:g} | SRX={row.srx_fraction:.6f}"


def _state_is_categorical(values: Any) -> bool:
    import numpy as np

    return np.issubdtype(np.asarray(values).dtype, np.integer)


def _build_main_window_class(QtCore: Any, QtWidgets: Any, QtInteractor: Any) -> Any:
    class MescaPostWindow(QtWidgets.QMainWindow):
        def __init__(self, output_dir: str | Path | None = None):
            super().__init__()
            self.output_dir: Path | None = None
            self.mesdb_files: list[Path] = []
            self.time_rows: list[TimeStep] = []
            self.post: Any | None = None

            self.setWindowTitle("MESCA Post")
            self.resize(1200, 800)
            self._build_ui()

            if output_dir is not None:
                self.set_output_dir(Path(output_dir))

        def _build_ui(self) -> None:
            central = QtWidgets.QWidget()
            root = QtWidgets.QVBoxLayout(central)

            top_bar = QtWidgets.QHBoxLayout()
            self.output_dir_edit = QtWidgets.QLineEdit()
            self.output_dir_edit.setReadOnly(True)
            browse_button = QtWidgets.QPushButton("Output Directory")
            browse_button.clicked.connect(self.choose_output_dir)
            refresh_button = QtWidgets.QPushButton("Refresh")
            refresh_button.clicked.connect(self.refresh_output_dir)
            top_bar.addWidget(self.output_dir_edit, 1)
            top_bar.addWidget(browse_button)
            top_bar.addWidget(refresh_button)

            controls = QtWidgets.QHBoxLayout()
            self.mesdb_combo = QtWidgets.QComboBox()
            self.mesdb_combo.currentIndexChanged.connect(self.on_mesdb_changed)
            self.state_combo = QtWidgets.QComboBox()
            self.state_combo.currentIndexChanged.connect(self.update_scalar_range_from_selection)
            self.mode_combo = QtWidgets.QComboBox()
            self.mode_combo.addItems(["Step", "Time"])
            self.mode_combo.currentIndexChanged.connect(self.on_mode_changed)
            self.step_spin = QtWidgets.QSpinBox()
            self.step_spin.setMinimum(0)
            self.step_spin.setMaximum(0)
            self.step_spin.valueChanged.connect(self.update_scalar_range_from_selection)
            self.time_combo = QtWidgets.QComboBox()
            self.time_combo.setEnabled(False)
            self.time_combo.currentIndexChanged.connect(self.update_scalar_range_from_selection)
            self.auto_range_checkbox = QtWidgets.QCheckBox("Auto range")
            self.auto_range_checkbox.setChecked(True)
            self.auto_range_checkbox.toggled.connect(self.on_auto_range_changed)
            self.scalar_min_spin = QtWidgets.QDoubleSpinBox()
            self.scalar_min_spin.setDecimals(6)
            self.scalar_min_spin.setRange(-1.0e30, 1.0e30)
            self.scalar_min_spin.setEnabled(False)
            self.scalar_max_spin = QtWidgets.QDoubleSpinBox()
            self.scalar_max_spin.setDecimals(6)
            self.scalar_max_spin.setRange(-1.0e30, 1.0e30)
            self.scalar_max_spin.setEnabled(False)
            plot_button = QtWidgets.QPushButton("Visualize")
            plot_button.clicked.connect(self.visualize)

            controls.addWidget(QtWidgets.QLabel("File"))
            controls.addWidget(self.mesdb_combo, 2)
            controls.addWidget(QtWidgets.QLabel("State"))
            controls.addWidget(self.state_combo, 1)
            controls.addWidget(QtWidgets.QLabel("Mode"))
            controls.addWidget(self.mode_combo)
            controls.addWidget(QtWidgets.QLabel("Step"))
            controls.addWidget(self.step_spin)
            controls.addWidget(QtWidgets.QLabel("Time"))
            controls.addWidget(self.time_combo, 2)
            controls.addWidget(self.auto_range_checkbox)
            controls.addWidget(QtWidgets.QLabel("Min"))
            controls.addWidget(self.scalar_min_spin)
            controls.addWidget(QtWidgets.QLabel("Max"))
            controls.addWidget(self.scalar_max_spin)
            controls.addWidget(plot_button)

            self.plotter = QtInteractor(central)
            self.status = QtWidgets.QLabel("")

            root.addLayout(top_bar)
            root.addLayout(controls)
            root.addWidget(self.plotter.interactor if hasattr(self.plotter, "interactor") else self.plotter, 1)
            root.addWidget(self.status)
            self.setCentralWidget(central)

        def choose_output_dir(self) -> None:
            initial = str(self.output_dir or Path.cwd())
            directory = QtWidgets.QFileDialog.getExistingDirectory(self, "Select MESCA Output Directory", initial)
            if directory:
                self.set_output_dir(Path(directory))

        def refresh_output_dir(self) -> None:
            if self.output_dir is not None:
                self.set_output_dir(self.output_dir)

        def set_output_dir(self, output_dir: Path) -> None:
            self.output_dir = output_dir
            self.output_dir_edit.setText(str(output_dir))
            self.mesdb_files = find_mesdb_files(output_dir)

            self.mesdb_combo.blockSignals(True)
            self.mesdb_combo.clear()
            for mesdb_file in self.mesdb_files:
                label = str(mesdb_file.relative_to(output_dir))
                self.mesdb_combo.addItem(label, str(mesdb_file))
            self.mesdb_combo.blockSignals(False)

            if self.mesdb_files:
                self.mesdb_combo.setCurrentIndex(0)
                self.load_mesdb(self.mesdb_files[0])
            else:
                self.post = None
                self.state_combo.clear()
                self.time_combo.clear()
                self.step_spin.setMaximum(0)
                self.status.setText("No .mesdb files found.")

        def on_mesdb_changed(self, index: int) -> None:
            if index < 0:
                return
            mesdb_file = Path(self.mesdb_combo.itemData(index))
            self.load_mesdb(mesdb_file)

        def load_mesdb(self, mesdb_file: Path) -> None:
            try:
                from core.mesca_post import MescaPost

                self.post = MescaPost(mesdb_file)
                states = self.post.load_step()
            except Exception as exc:
                self.post = None
                self.state_combo.clear()
                self.status.setText(f"Failed to load {mesdb_file.name}: {exc}")
                return

            self.state_combo.clear()
            self.state_combo.addItems(sorted(states.keys()))
            self.step_spin.setMinimum(0)
            self.step_spin.setMaximum(max(0, self.post.last_step))
            self.step_spin.setValue(self.post.last_step)
            self.load_time_rows(mesdb_file)
            self.update_scalar_range_from_selection()
            self.status.setText(f"Loaded {mesdb_file.name}, last step {self.post.last_step}.")
            if self.state_combo.count():
                self.visualize()

        def load_time_rows(self, mesdb_file: Path) -> None:
            self.time_rows = []
            self.time_combo.clear()
            time_file = find_time_file(mesdb_file)
            if time_file is None:
                self.time_combo.setEnabled(False)
                return

            try:
                self.time_rows = read_time_steps(time_file)
            except Exception as exc:
                self.time_combo.setEnabled(False)
                self.status.setText(f"Failed to read time file {time_file.name}: {exc}")
                return

            for row in self.time_rows:
                self.time_combo.addItem(_time_label(row), row.step)
            self.time_combo.setEnabled(bool(self.time_rows) and self.mode_combo.currentText() == "Time")
            if self.time_rows:
                self.time_combo.setCurrentIndex(len(self.time_rows) - 1)

        def on_mode_changed(self, *_args: Any) -> None:
            use_time = self.mode_combo.currentText() == "Time"
            self.step_spin.setEnabled(not use_time)
            self.time_combo.setEnabled(use_time and bool(self.time_rows))

        def selected_step(self) -> int:
            if self.mode_combo.currentText() == "Time" and self.time_combo.currentIndex() >= 0:
                return int(self.time_combo.currentData())
            return int(self.step_spin.value())

        def on_auto_range_changed(self, checked: bool) -> None:
            self.scalar_min_spin.setEnabled(not checked)
            self.scalar_max_spin.setEnabled(not checked)
            if checked:
                self.update_scalar_range_from_selection()

        def update_scalar_range_from_selection(self, *_args: Any) -> None:
            if self.post is None or self.state_combo.currentText() == "":
                return

            try:
                import numpy as np

                states = self.post.load_step(self.selected_step())
                values = np.asarray(states[self.state_combo.currentText()], dtype=float)
                finite_values = values[np.isfinite(values)]
                if finite_values.size == 0:
                    return
            except Exception:
                return

            self.scalar_min_spin.blockSignals(True)
            self.scalar_max_spin.blockSignals(True)
            self.scalar_min_spin.setValue(float(np.min(finite_values)))
            self.scalar_max_spin.setValue(float(np.max(finite_values)))
            self.scalar_min_spin.blockSignals(False)
            self.scalar_max_spin.blockSignals(False)

        def selected_clim(self) -> tuple[float, float] | None:
            if self.auto_range_checkbox.isChecked():
                return None

            scalar_min = float(self.scalar_min_spin.value())
            scalar_max = float(self.scalar_max_spin.value())
            if scalar_min >= scalar_max:
                raise ValueError("Scalar range min must be smaller than max.")
            return scalar_min, scalar_max

        def visualize(self) -> None:
            if self.post is None or self.state_combo.currentText() == "":
                return

            state_name = self.state_combo.currentText()
            step = self.selected_step()

            try:
                states = self.post.load_step(step)
                if state_name not in states:
                    raise KeyError(f"State {state_name!r} is not available at step {step}.")
                grid = self.post.to_pyvista(step=step, active_scalars=state_name)
            except Exception as exc:
                self.status.setText(f"Failed to build visualization: {exc}")
                return

            categories = _state_is_categorical(states[state_name])
            try:
                clim = self.selected_clim()
            except ValueError as exc:
                self.status.setText(str(exc))
                return

            mesh_kwargs = {
                "scalars": state_name,
                "show_edges": False,
                "categories": categories,
                "cmap": "viridis",
            }
            if clim is not None:
                mesh_kwargs["clim"] = clim

            self.plotter.clear()
            self.plotter.add_mesh(grid, **mesh_kwargs)
            self.plotter.add_axes()
            self.plotter.view_xy()
            self.plotter.render()
            self.status.setText(f"Showing {state_name} at step {step}.")

        def closeEvent(self, event: Any) -> None:
            try:
                self.plotter.close()
            finally:
                event.accept()

    return MescaPostWindow


def run_app(output_dir: str | Path | None = None) -> int:
    QtCore, QtWidgets = _load_qt_binding()
    QtInteractor = _load_qt_interactor()

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv)

    window_cls = _build_main_window_class(QtCore, QtWidgets, QtInteractor)
    window = window_cls(output_dir)
    window.show()
    return app.exec() if hasattr(app, "exec") else app.exec_()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Post-process MESCA .mesdb files with PyQt and PyVista.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="MESCA output directory containing .mesdb files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return run_app(args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())

# SRX Simulation Project Structure and Parameter Guide

This document describes the current MESCA static recrystallization (SRX)
workflow, where the main source files live, and how the most important JSON
parameters affect the simulated SRX result.

## Project Structure

```text
mesca/
|-- main.py                         # CLI entry point for MESCA runs
|-- post_app.py                     # Post-processing app/utility code
|-- configs/
|   |-- calculation.json            # Main JSON calculation input
|-- configurer/
|   |-- srx_configurer.py           # JSON schema defaults, validation, and config mapping
|   `-- ca_config.py                # Backward-compatible alias for SRXConfigurer
|-- core/
|   |-- mesca.py                    # High-level orchestration: config -> CA model -> SRX solver
|   |-- damask_reader.py            # DAMASK labels/results -> legacy CA domain conversion
|   |-- CAData.py                   # Legacy CA data/domain structures and .dat/.mesdb I/O
|   |-- general_functions.py        # Mobility, nucleation, growth, coarsening helper formulas
|   |-- mesca_post.py               # Result loading/post-processing helpers
|   `-- srx/
|       `-- srx_solver.py           # Main SRX time integration loop
|-- test/
|   |-- damask_model/               # Sample labels and pixel-size input
|   |-- damask_result/              # Sample stored-energy input
|   `-- test_*.py                   # Unit tests
|-- docs/                           # Project documentation
`-- temp/                           # Generated run outputs
```

## Run Flow

The normal command-line workflow is:

```powershell
python main.py -c configs/calculation.json -o temp -m srx
```

For initialization without running SRX:

```powershell
python main.py -c configs/calculation.json -o temp --initialize-only
```

The execution path is:

1. `main.py` parses CLI arguments and creates `core.mesca.MESCA`.
2. `MESCA.initialize()` calls `damask_to_ca_from_config()`.
3. `core/damask_reader.py` reads `damask_input`:
   - `labels_file` defines the grain/material label grid.
   - `pixel_size_file` defines the CA cell length scale.
   - `deformation_energy.file` supplies stored energy, optionally converted from Pa to J/mol.
   - `orientation.generate` can generate one random orientation value per label.
   - `ca_conversion` controls phase assignment, result inclusion, and grain-boundary update.
4. The generated CA model is written as `<project_name>_initial_ca.dat`.
5. `core/srx/srx_solver.py` reads the same JSON through `CAConfig`/`SRXConfigurer`,
   initializes SRX states, then advances nucleation, growth, coarsening, recovery,
   and output saving.
6. Outputs are written under `output_dir/<uuid>/`.

Typical output files are:

```text
<project_name>.mesdb
<project_name>.json
<project_name>_time.txt
<project_name>_step0001_N_SRX.npy
<project_name>_step0001_N_PT_GB.npy
<project_name>_step0001_N_GRAIN.npy
<project_name>_step0001_N_STRAIN_ENERGY.npy
<project_name>_step0001_srx.png
```

`<project_name>_time.txt` contains saved step, simulation time, and total SRX
fraction. The `.npy` arrays are controlled by
`calculation_settings.output_variables`.

## Configuration Layout

The active SRX input is `configs/calculation.json`.

Top-level sections:

- `project_name`: output stem for `.mesdb`, `.json`, `.npy`, `.png`, and time files.
- `damask_input`: source microstructure and stored-energy data used to build the initial CA model.
- `phase_property`: one or more phase-specific material, SRX, recovery, mobility, and curvature settings.
- `loadcases`: thermal schedule for the simulation.
- `calculation_settings`: active phase, timestep, save cadence, output variables, and other global controls.

`calculation_settings.enabled_phase` selects the `phase_property` entry whose
`phase_index` is used for the active SRX calculation. Most phase-sensitive
parameters below are read from that selected entry.

## Parameters That Control SRX Results

### Initial Microstructure and Driving Force

These parameters determine the grid, cell size, grains, grain boundaries, and
stored energy that the SRX solver starts from.

| JSON path | Effect |
| --- | --- |
| `damask_input.labels_file` | Defines the initial grain labels. More grain boundaries and smaller grains usually create more sites affected by boundary state and coarsening. |
| `damask_input.pixel_size_file` + `pixel_size_key` | Defines cell size. The solver stores `Lc = pixel_size * 1e-6`; this appears in nucleation, growth, coarsening, and adaptive timestep formulas. |
| `damask_input.deformation_energy.file` | Defines stored strain energy. Higher local `N_STRAIN_ENERGY` increases nucleation probability and growth driving force. |
| `damask_input.deformation_energy.convert_to_j_per_mol` | If true, treats the input as Pa and multiplies by molar volume to produce J/mol. This strongly changes the energy scale seen by SRX. |
| `damask_input.ca_conversion.phase` | Overrides the phase assigned to all cells during CA conversion. If null, the default ferrite phase is used. |
| `damask_input.ca_conversion.update_grain_boundaries` | Recomputes `N_PT_GB` from neighboring grain labels. SRX output visualization and grain-boundary energy depend on this state. |

### Thermal Loadcase

`loadcases[0]` is the active thermal schedule. Supported modes are
`isothermal`, `isochronal`, and `mixed`.

| JSON path | Effect |
| --- | --- |
| `loadcases[0].temperature` | Isothermal temperature in Kelvin. Higher temperature increases nucleation and mobility through Arrhenius terms. |
| `loadcases[0].total_time` | Total simulated time for isothermal runs. Longer time gives nucleation, growth, recovery, and coarsening more opportunities to act. |
| `start_temperature`, `end_temperature`, `heating_rate` | Isochronal schedule. Temperature changes during the run, so mobility and nucleation probability change over time. |
| `target_temperature`, `soaking_time` | Mixed schedule. Heating proceeds to target temperature, then the solver holds for the soak time. |

### Nucleation Controls

Nucleation is computed in `SRX_SOLVER.calculateNucleationP()` using
`nucleationProbability1()`:

```text
probability ~ energy_scale * exp(-srx_activation_energy / (R * T)) * timestep * Lc
```

The solver clips probabilities to `[0, 1]`.

| JSON path | Effect |
| --- | --- |
| `phase_property[].srx.c0` | Base nucleation scale. Increasing it raises nucleation probability. |
| `phase_property[].srx.nucleation_ratio1` | Multiplies `c0` for the high-energy nucleation coefficient. Higher values increase nucleation in high stored-energy cells. |
| `phase_property[].srx.nucleation_ratio2` | Multiplies `c0` for the low/mid-energy nucleation coefficient. Higher values increase nucleation below the high-energy threshold. |
| `phase_property[].srx.criticle_ratio1` | Sets one stored-energy threshold as `max(E) * criticle_ratio1`. This affects where the high nucleation coefficient applies. |
| `phase_property[].srx.criticle_ratio2` | Sets the second threshold as `max(E) * criticle_ratio2`. Between both thresholds, the coefficient is interpolated. |
| `phase_property[].material_properties.srx_activation_energy` | Arrhenius barrier for nucleation. Higher values suppress nucleation at the same temperature. |
| `calculation_settings.fixed_time_step` or adaptive timestep | Larger timesteps increase per-step nucleation probability, but also change temporal resolution. |

Note: the JSON uses the legacy spelling `criticle`; keep that spelling in the
config keys.

### Growth Controls

Growth happens at cells marked as SRX fronts. In `grow_F()`, each front cell
accumulates transformed fraction:

```text
step_fraction = c1 * mobility * local_stored_energy * timestep / Lc * neighbor_factor
```

When a front cell reaches about `0.999`, it becomes recrystallized, its stored
energy is reset to zero, and its grain id switches to a neighboring SRX grain.

| JSON path | Effect |
| --- | --- |
| `phase_property[].srx.c1` | Direct growth multiplier. Increasing it speeds SRX front advance and raises total SRX fraction faster. |
| `phase_property[].mobility.coefficient` | Base mobility coefficient. Higher values speed growth and coarsening. |
| `phase_property[].mobility.activation_energy` | Mobility Arrhenius barrier. Higher values reduce mobility at the same temperature. |
| `phase_property[].mobility.scale` | Direct multiplier on mobility. Higher values speed growth and coarsening. |
| `damask_input.deformation_energy.file` | Growth driving force uses local `N_STRAIN_ENERGY`. Higher stored energy grows faster. |
| `damask_input.pixel_size_file` | Smaller cells reduce `Lc`, which increases growth fraction per timestep. |

### Coarsening Controls

Coarsening runs in `coarseningF()` on recrystallized grain-boundary cells. The
effective coefficient is:

```text
coarsening_coefficient = c2 * boundary_energy * mobility
```

The per-step coarsening fraction also depends on curvature, timestep, pinning,
and `Lc`.

| JSON path | Effect |
| --- | --- |
| `phase_property[].srx.c2` | Direct coarsening multiplier. Increasing it speeds recrystallized grain coarsening. |
| `phase_property[].material_properties.boundary_energy` | Raises grain-boundary energy and coarsening coefficient. It also affects initial grain-boundary energy if `enable_gbe` is enabled. |
| `phase_property[].srx.coarsening_frequency` | Coarsening is attempted when `STEP % coarsening_frequency == 0`. Smaller values run coarsening more often. |
| `phase_property[].srx.pinning` | If a coarsening cell is in a high-energy pinning zone and `pinning > 0`, the coarsening increment is multiplied by this value. Values below 1 slow those cells. |
| `phase_property[].srx.pinning_criticle` | Defines the pinning zone as `N_STRAIN_ENERGY >= max(E) * pinning_criticle`. Lower values include more cells in the pinning zone. |
| `phase_property[].driving_force.curvature_coefficient_a` | Used by the current curvature calculation for coarsening. Higher values increase curvature-driven coarsening increments. |

Implementation note: `enable_coarsening` is parsed into `SRX_enableCoarsening`,
but the current `run()` loop does not check it; coarsening is controlled by
`coarsening_frequency`.

### Grain-Boundary Energy

| JSON path | Effect |
| --- | --- |
| `phase_property[].srx.enable_gbe` | If true, `precalculation()` computes grain-boundary energy and adds it to cell energy before nucleation. This can increase nucleation probability near boundaries. |
| `phase_property[].material_properties.boundary_energy` | Sets the boundary-energy scale used by `GB_energy2()` and by coarsening. |

Several later GBE update blocks in the solver are currently disabled with
`and False`, so `enable_gbe` mainly affects the precalculated initial energy
field.

### Recovery Controls

Recovery reduces stored energy during the run, which lowers later nucleation
and growth driving force.

| JSON path | Effect |
| --- | --- |
| `phase_property[].srv.mode` | `1` uses `recovery()`, `2` uses exponential `recovery2()`, other values skip recovery in the current loop. |
| `phase_property[].srv.c1` | Recovery strength for `mode = 1`. Higher values reduce stored energy faster. |
| `phase_property[].srv.t0_700`, `t0_680`, `t0_650` | Interpolated time constants for `mode = 2`. Smaller values make exponential recovery faster. |
| `phase_property[].material_properties.shear_modulus_20`, `shear_modulus_800` | Used to interpolate shear modulus for `mode = 1` recovery. |

### Timestep and Save Controls

| JSON path | Effect |
| --- | --- |
| `calculation_settings.enable_adaptive_timestep` | If true, timestep is recomputed from `max_step_fraction`, `Lc`, maximum stored energy, and mobility. If false, `fixed_time_step` is used. |
| `calculation_settings.max_step_fraction` | Adaptive timestep target. Larger values permit larger timesteps and faster apparent per-step evolution. |
| `calculation_settings.max_time_step` | Parsed but not currently used by `getAdaptiveTimestep()`. |
| `calculation_settings.fixed_time_step` | Constant timestep when adaptive timestep is disabled. |
| `calculation_settings.result_output_frequency` | Forces saving every N solver steps. Smaller values produce more output files. |
| `calculation_settings.max_save_time_step` | Save interval for isothermal runs. |
| `calculation_settings.max_save_temperature_step` | Save interval for heating runs. |
| `calculation_settings.output_variables` | Names of CA state arrays saved as `.npy` files at output steps. |
| `calculation_settings.max_output_steps` | Stops the run once this many saved output steps have been written. |

`calculate_srx` is parsed into `calculateSRX`, but the current CLI path runs
the SRX solver whenever `mode` is `srx`.

## Practical Parameter Tuning

Use one change at a time and compare `<project_name>_time.txt` total SRX
fraction plus the saved `N_SRX`, `N_GRAIN`, and `N_STRAIN_ENERGY` arrays.

- To increase the number of nuclei: raise `srx.c0`, raise
  `nucleation_ratio1/2`, lower `srx_activation_energy`, raise temperature, or
  increase stored-energy input.
- To make recrystallized fronts move faster: raise `srx.c1`, raise
  `mobility.scale`, raise `mobility.coefficient`, lower
  `mobility.activation_energy`, raise temperature, or use a smaller cell size.
- To make recrystallized grains coarsen faster: raise `srx.c2`, raise
  `boundary_energy`, raise mobility, lower `coarsening_frequency`, or reduce
  pinning influence.
- To slow the simulation physically: lower temperature, lower stored energy,
  raise activation energies, lower `c0/c1/c2`, or strengthen recovery.
- To produce more detailed time histories: lower `result_output_frequency`,
  lower `max_save_time_step`, lower `max_save_temperature_step`, and keep
  `max_output_steps` high enough.

## Output Interpretation

- `N_SRX`: SRX state, where the solver uses deformed, front, and recrystallized
  states internally.
- `N_SRX_FRACTION`: per-cell transformed fraction. This is used to compute the
  total SRX fraction written to `<project_name>_time.txt`.
- `N_GRAIN`: grain ids. New SRX nuclei start at
  `calculation_settings.srx_grain_start` and increment for each nucleus.
- `N_STRAIN_ENERGY`: remaining stored energy after nucleation, growth, and
  recovery updates.
- `N_PT_GB`: grain-boundary state, updated when cells nucleate, transform, or
  coarsen.

For visual checks, run with `--debug` to create `debug.png` for the latest
saved `.npy` arrays, and inspect the per-step `<project_name>_stepXXXX_srx.png`
files for SRX fronts and recrystallized regions.

# MESCA

Legacy static recrystallization cellular automaton code updated to run on Python 3.10+.

## Requirements

- Python 3.10 or newer
- `numpy>=1.23`

## Quick Start

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the legacy SRX solver example:

```powershell
python -m SRX.CA_SRX_SOLVER_0_2
```

The sample input data is stored in `test/CA_WP_1.dat` and the calculation settings are in `configs/calculation.json`. Phase-sensitive sections in that file live under `phase_property` entries, each with a numeric `phase_index`, `calculation_settings.enabled_phase` selects which phase entry is active by default, and `calculation_settings.srx_grain_start` controls the starting grain id used for SRX nuclei.

## determine of meterial parameters
- boundary energy: http://mimp.materials.cmu.edu/rohrer/papers/2015_03.pdf
- srx kinetics: https://www.sciencedirect.com/science/article/pii/S1359645413004187
  - C0: control nucleation
  - C1: control growth
  - C2: control coarsening
import json
import os
from copy import deepcopy
from pathlib import Path

from core.general_functions import linear_interpolation
from state_constants import C_KELVEN_ZERO, C_PT_FERRITE, C_SRX_F_START


DEFAULT_PHASE_INDEX = C_PT_FERRITE

DEFAULT_SRX_CONFIG = {
    "phase_property": [
        {
            "phase_index": DEFAULT_PHASE_INDEX,
            "material_properties": {
                "shear_modulus_20": 8.0e10,
                "shear_modulus_800": 3.2e10,
                "burgers_vector": 2.58e-10,
                "srx_activation_energy": 1.7e5,
                "boundary_energy": 0.56,
            },
            "srx": {
                "nucleation_ratio1": 28.0,
                "nucleation_ratio2": 0.3,
                "criticle_ratio1": 0.68,
                "criticle_ratio2": 0.4,
                "c0": 1.0e18,
                "c1": 2.5e-1,
                "c2": 5.0e1,
                "enable_zener_pinning": 0,
                "zener_coeff": 1.0,
                "pinning": 3.0e-2,
                "pinning_criticle": 0.7,
                "enable_gbe": 1,
                "enable_coarsening": 1,
                "coarsening_frequency": 5,
            },
            "srv": {
                "c1": 2.0e24,
                "t0_700": 1.0,
                "t0_680": 1.0,
                "t0_650": 1.0,
                "mode": 1,
            },
            "mobility": {
                "coefficient": 1.68e10,
                "activation_energy": 325000.0,
                "scale": 2.0,
                "gb_scale": 5.0,
            },
            "driving_force": {
                "curvature_coefficient": 20.0,
                "curvature_coefficient_a": 5.0,
                "curvature_criticle": 0.5,
                "curvature_criticle_a": 20.0,
                "curvature_range": 3,
                "kink_criticle": 20,
                "curvature_kink": 13.0,
            },
        }
    ],
    "loadcases": [
        {
            "mode": "isothermal",
            "temperature": 700.0 + C_KELVEN_ZERO,
            "total_time": 1.0,
        }
    ],
    "calculation_settings": {
        "enabled_phase": DEFAULT_PHASE_INDEX,
        "srx_grain_start": C_SRX_F_START,
        "calculate_srx": 1,
        "thicken_gb": 1,
        "enable_curvature": 0,
        "enable_double_curvature": 0,
        "curvature_driven_criticle": 0.1,
        "enable_adaptive_timestep": 1,
        "curvature_offset_scale": 0.1,
        "max_save_temperature_step": 10.0,
        "max_save_time_step": 1000.0,
        "max_step_fraction": 0.1,
        "max_time_step": 2.0,
        "max_temperature_step": 2.0,
        "result_output_frequency": 50,
        "output_variables": ["N_SRX", "N_SRX_FRACTION", "N_GRAIN", "N_PT_GB"],
        "max_output_steps": 300,
        "fixed_time_step": 1.0e-3,
        "stop_srx_fraction": 0.99,
    },
}


def _deep_update(base, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


class SRXConfigurer:
    def __init__(self, config_file, phase_index=None):
        self.configFile = str(config_file)
        self.phase_index_override = phase_index
        self.data = self.readCalculationConfig(config_file)

    def readCalculationConfig(self, config_file):
        path = Path(config_file)
        if path.suffix.lower() != ".json":
            raise ValueError(f"SRXConfigurer expects a JSON config file, got {path}.")
        config_data = self._read_json_config(path)
        self._apply_config(config_data)
        return config_data

    def _read_json_config(self, path):
        with path.open("r", encoding="utf-8") as inputf:
            user_data = json.load(inputf)
        config_data = deepcopy(DEFAULT_SRX_CONFIG)
        _deep_update(config_data, user_data)
        self._normalize_phase_properties(config_data)
        self._validate_config_data(config_data)
        return config_data

    def _normalize_phase_properties(self, config_data):
        phase_template = DEFAULT_SRX_CONFIG["phase_property"][0]
        normalized = []
        for phase_property in config_data.get("phase_property", []):
            merged = deepcopy(phase_template)
            _deep_update(merged, phase_property)
            merged["phase_index"] = int(merged["phase_index"])
            normalized.append(merged)
        config_data["phase_property"] = normalized

    def _validate_config_data(self, config_data):
        phase_property = config_data.get("phase_property")
        if not isinstance(phase_property, list) or not phase_property:
            raise ValueError("SRXConfigurer requires a non-empty 'phase_property' list in the JSON config.")

        loadcases = config_data.get("loadcases")
        if not isinstance(loadcases, list) or not loadcases:
            raise ValueError("SRXConfigurer requires a non-empty 'loadcases' list in the JSON config.")
        for loadcase in loadcases:
            self._validate_loadcase(loadcase)

        calculation_settings = config_data.get("calculation_settings")
        if not isinstance(calculation_settings, dict):
            raise ValueError("SRXConfigurer requires a 'calculation_settings' object in the JSON config.")

        enabled_phase = calculation_settings.get("enabled_phase")
        if enabled_phase is None:
            raise ValueError("SRXConfigurer requires 'calculation_settings.enabled_phase' in the JSON config.")

        self.get_phase_config(enabled_phase, config_data)

    @staticmethod
    def _validate_loadcase(loadcase):
        if not isinstance(loadcase, dict):
            raise ValueError("Each loadcase must be a JSON object.")

        mode = loadcase.get("mode")
        required_fields = {
            "isothermal": ("temperature", "total_time"),
            "isochronal": ("start_temperature", "heating_rate", "end_temperature"),
            "mixed": ("start_temperature", "target_temperature", "heating_rate", "soaking_time"),
        }
        if mode not in required_fields:
            raise ValueError("Loadcase mode must be one of: isothermal, isochronal, mixed.")

        missing_fields = [field for field in required_fields[mode] if field not in loadcase]
        if missing_fields:
            missing = ", ".join(missing_fields)
            raise ValueError(f"Loadcase mode '{mode}' is missing required fields: {missing}.")

    def _apply_config(self, config_data):
        phase_index = self.phase_index_override
        if phase_index is None:
            phase_index = config_data["calculation_settings"]["enabled_phase"]
        self.phase_index = int(phase_index)
        phase_config = self.get_phase_config(self.phase_index, config_data)

        mp = phase_config["material_properties"]
        srx = phase_config["srx"]
        srv = phase_config["srv"]
        mobility = phase_config["mobility"]
        driving = phase_config["driving_force"]
        self.loadcases = deepcopy(config_data["loadcases"])
        self.primaryLoadcase = deepcopy(self.loadcases[0])
        calc = config_data["calculation_settings"]

        self.enabledPhase = int(calc["enabled_phase"])
        self.SRXgrainstart = int(calc["srx_grain_start"])
        self.shear_modulus_20 = float(mp["shear_modulus_20"])
        self.shear_modulus_800 = float(mp["shear_modulus_800"])
        self.burgersVector = float(mp["burgers_vector"])
        self.SRX_Q = float(mp["srx_activation_energy"])
        self.boundary_energy = float(mp["boundary_energy"])

        self.SRX_nucleation_ratio1 = float(srx["nucleation_ratio1"])
        self.SRX_nucleation_ratio2 = float(srx["nucleation_ratio2"])
        self.SRX_criticle_ratio1 = float(srx["criticle_ratio1"])
        self.SRX_criticle_ratio2 = float(srx["criticle_ratio2"])
        self.SRX_C0 = float(srx["c0"])
        self.SRX_C1 = float(srx["c1"])
        self.SRX_C2 = float(srx["c2"])
        self.SRX_enable_Zpinning = int(srx["enable_zener_pinning"])
        self.SRX_Zener_coeff = float(srx["zener_coeff"])
        self.SRX_pinning = float(srx["pinning"])
        self.SRX_pinning_criticle = float(srx["pinning_criticle"])
        self.SRX_enableGBE = int(srx["enable_gbe"])
        self.SRX_enableCoarsening = int(srx["enable_coarsening"])
        self.SRX_coarsening_frequency = int(srx["coarsening_frequency"])

        self.SRV_C1 = float(srv["c1"])
        self.SRV_t0_700 = float(srv["t0_700"])
        self.SRV_t0_680 = float(srv["t0_680"])
        self.SRV_t0_650 = float(srv["t0_650"])
        self.SRV_mode = int(srv["mode"])

        self.mobilityCoeff = float(mobility["coefficient"])
        self.mobilityQ = float(mobility["activation_energy"])
        self.mobilityScale = float(mobility["scale"])
        self.mobilityScaleGB = float(mobility["gb_scale"])

        self.curvatureCoeff = float(driving["curvature_coefficient"])
        self.curvatureCoeffA = float(driving["curvature_coefficient_a"])
        self.curvatureCriticle = float(driving["curvature_criticle"])
        self.curvatureCriticleA = float(driving["curvature_criticle_a"])
        self.curvatureRange = int(driving["curvature_range"])
        self.kinkCriticle = int(driving["kink_criticle"])
        self.curvatureKink = float(driving["curvature_kink"])

        self.calculateSRX = int(calc["calculate_srx"])
        self.thickenGB = int(calc["thicken_gb"])
        self.enableCurvature = int(calc["enable_curvature"])
        self.enableDoubleCurvature = int(calc["enable_double_curvature"])
        self.curvatureScaleCriticle = float(calc["curvature_driven_criticle"])
        self.enableAdaptiveTimestep = int(calc["enable_adaptive_timestep"])
        self.curvatureOffsetScale = float(calc["curvature_offset_scale"])
        self.maxSaveTempStep = float(calc["max_save_temperature_step"])
        self.maxSaveTimeStep = float(calc["max_save_time_step"])
        self.maxStepFraction = float(calc["max_step_fraction"])
        self.maxTimestep = float(calc["max_time_step"])
        self.maxTemperatureStep = float(calc["max_temperature_step"])
        self.resultOutputFrequency = int(calc["result_output_frequency"])
        self.outputVariables = list(calc["output_variables"])
        self.maxOutputSteps = int(calc["max_output_steps"])
        self.fixedTimestep = float(calc["fixed_time_step"])
        self.stopSRXFraction = float(calc.get("stop_srx_fraction", 1.0))

    def activate_phase(self, phase_index):
        self.phase_index_override = int(phase_index)
        self.data["calculation_settings"]["enabled_phase"] = self.phase_index_override
        self._apply_config(self.data)

    @staticmethod
    def get_phase_config(phase_index, config_data):
        target_phase = int(phase_index)
        for phase_property in config_data.get("phase_property", []):
            if int(phase_property["phase_index"]) == target_phase:
                return phase_property
        available = ", ".join(str(item["phase_index"]) for item in config_data.get("phase_property", [])) or "<none>"
        raise KeyError(f"Phase index {phase_index} is not configured. Available phases: {available}.")

    def get_recovery_t0(self, T):
        if T >= 680 + C_KELVEN_ZERO:
            return linear_interpolation(
                T,
                700 + C_KELVEN_ZERO,
                self.SRV_t0_700,
                680 + C_KELVEN_ZERO,
                self.SRV_t0_680,
            )
        return linear_interpolation(
            T,
            680 + C_KELVEN_ZERO,
            self.SRV_t0_680,
            650 + C_KELVEN_ZERO,
            self.SRV_t0_650,
        )

    def get_shear_modulus_kelvin_T(self, T):
        return linear_interpolation(
            T,
            20 + C_KELVEN_ZERO,
            self.shear_modulus_20,
            800 + C_KELVEN_ZERO,
            self.shear_modulus_800,
        )

    def to_dict(self):
        return deepcopy(self.data)

    def writeConfigFile(self, resultFile):
        configfilename = os.path.basename(resultFile).split(".")[0] + ".json"
        filename = os.path.join(os.path.dirname(resultFile), configfilename)
        with open(filename, "w", encoding="utf-8") as outputf:
            json.dump(self.data, outputf, indent=2)

    @classmethod
    def write_default_json(cls, filepath):
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as outputf:
            json.dump(DEFAULT_SRX_CONFIG, outputf, indent=2)

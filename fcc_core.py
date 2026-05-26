# -*- coding: utf-8 -*-
"""
FCC-ZeoLab v3.0-rc4 — modular scientific core.

This module contains only configuration objects, validation logic, numerical
models, economics, calibration, sensitivity analysis, and report generation.
It deliberately avoids any dependency on Tkinter or GUI-specific state.

The models are phenomenological and educational. They are intended to teach
FCC trends and software architecture, not to replace pilot-plant data,
proprietary refinery models, commercial FCC simulators, or rigorous CFD.
"""
from __future__ import annotations

import csv
import dataclasses
import datetime as _dt
import html
import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:  # SciPy is optional. The GUI exposes this status to the user.
    from scipy.optimize import least_squares
    SCIPY_AVAILABLE = True
except Exception:  # pragma: no cover - depends on user environment
    least_squares = None
    SCIPY_AVAILABLE = False

GAS_CONSTANT = 8.314462618
APP_VERSION = "FCC-ZeoLab v3.0-rc4 — Modular English Edition"
DEFAULT_CONFIG_DIR = Path("fcc_zeolab_v3_configs")
DEFAULT_RESULTS_DIR = Path("fcc_zeolab_v3_results")


# =============================================================================
# Data classes
# =============================================================================

@dataclass
class ZeoliteConfig:
    """Shape-selective catalyst descriptor used by the phenomenological model."""

    name: str
    pore_diameter_angstrom: float
    acidity_index: float
    metal_tolerance_index: float
    coke_tendency_index: float
    gasoline_selectivity_bias: float
    diesel_selectivity_bias: float
    lpg_selectivity_bias: float
    description: str = ""


@dataclass
class FeedConfig:
    """Simplified FCC feed characterization."""

    name: str = "Default VGO-like feed"
    aromatic_fraction: float = 0.35
    heavy_fraction: float = 0.20
    metals_index: float = 0.30
    sulfur_index: float = 0.20
    nitrogen_index: float = 0.15
    feed_temperature_c: float = 260.0
    heavy_mass_fraction: float = 0.88
    diesel_mass_fraction: float = 0.08
    gasoline_mass_fraction: float = 0.03
    lpg_mass_fraction: float = 0.01

    def normalized_lumps(self) -> Dict[str, float]:
        """Return a normalized initial mass fraction dictionary for H/D/G/L/S/C."""
        raw = {
            "heavy": max(self.heavy_mass_fraction, 0.0),
            "diesel": max(self.diesel_mass_fraction, 0.0),
            "gasoline": max(self.gasoline_mass_fraction, 0.0),
            "lpg": max(self.lpg_mass_fraction, 0.0),
            "dry_gas": 0.0,
            "coke": 0.0,
        }
        total = sum(raw.values())
        if total <= 0:
            raise ValueError("The feed has zero total initial lump mass.")
        return {key: value / total for key, value in raw.items()}


@dataclass
class OperatingConditions:
    """Main operating variables for the FCC riser and regenerator."""

    zeolite_name: str = "FAU/Y"
    riser_temperature_c: float = 520.0
    residence_time_s: float = 3.0
    catalyst_to_oil_ratio: float = 6.0
    severity_index: float = 0.55
    regenerated_catalyst_temperature_c: float = 700.0
    regenerator_temperature_c: float = 690.0
    catalyst_circulation_kg_per_kg_feed: float = 6.0
    oxygen_excess_fraction: float = 0.15


@dataclass
class KineticParameters:
    """Effective lumped FCC kinetic parameters.

    The constants are educational apparent rates in s⁻¹ at the reference
    temperature. They are not universal kinetic constants.
    """

    reference_temperature_c: float = 520.0
    apparent_activation_energy_j_per_mol: float = 72000.0
    deactivation_by_coke: float = 1.8
    heavy_to_diesel: float = 0.20
    heavy_to_gasoline: float = 0.34
    heavy_to_lpg: float = 0.08
    heavy_to_dry_gas: float = 0.025
    heavy_to_coke: float = 0.035
    diesel_to_gasoline: float = 0.16
    diesel_to_lpg: float = 0.055
    diesel_to_dry_gas: float = 0.018
    diesel_to_coke: float = 0.018
    gasoline_to_lpg: float = 0.075
    gasoline_to_dry_gas: float = 0.030
    gasoline_to_coke: float = 0.012

    def as_vector(self) -> np.ndarray:
        """Return the adjustable subset as a vector for calibration."""
        names = calibration_parameter_names()
        return np.array([getattr(self, name) for name in names], dtype=float)

    def with_vector(self, vector: Sequence[float]) -> "KineticParameters":
        """Return a copy with the adjustable subset replaced by *vector*."""
        data = asdict(self)
        for name, value in zip(calibration_parameter_names(), vector):
            data[name] = float(value)
        return KineticParameters(**data)


@dataclass
class RiserEnergyConfig:
    """Parameters used by the simplified riser energy balance."""

    catalyst_heat_capacity_kj_per_kg_k: float = 1.10
    oil_heat_capacity_kj_per_kg_k: float = 2.40
    vaporization_heat_kj_per_kg_feed: float = 230.0
    cracking_heat_kj_per_kg_converted: float = 420.0
    heat_loss_fraction: float = 0.04
    effective_thermal_mass_multiplier: float = 1.00


@dataclass
class RegeneratorConfig:
    """Parameters used by the simplified regenerator coupling."""

    coke_combustion_heat_kj_per_kg_coke: float = 32000.0
    coke_burn_fraction: float = 0.96
    co2_selectivity: float = 0.92
    regenerator_heat_loss_fraction: float = 0.08
    afterburn_sensitivity: float = 0.35
    irreversible_deactivation_per_cycle: float = 0.004


@dataclass
class EconomicsConfig:
    """Economic assumptions for didactic profit calculation."""

    lpg_price_per_t: float = 520.0
    gasoline_price_per_t: float = 850.0
    diesel_price_per_t: float = 760.0
    dry_gas_price_per_t: float = 180.0
    feed_cost_per_t: float = 420.0
    energy_cost_per_t_feed: float = 35.0
    coke_penalty_per_t_coke: float = 95.0
    co2_penalty_per_t_co2: float = 45.0
    activity_loss_penalty: float = 160.0
    severity_penalty_factor: float = 12.0


@dataclass
class BoundsConfig:
    """Industrial-like operating bounds used for validation and optimization."""

    riser_temperature_min_c: float = 480.0
    riser_temperature_max_c: float = 560.0
    regenerator_temperature_min_c: float = 650.0
    regenerator_temperature_max_c: float = 760.0
    regenerated_catalyst_temperature_min_c: float = 620.0
    regenerated_catalyst_temperature_max_c: float = 780.0
    residence_time_min_s: float = 1.0
    residence_time_max_s: float = 8.0
    catalyst_to_oil_min: float = 2.0
    catalyst_to_oil_max: float = 12.0
    severity_min: float = 0.0
    severity_max: float = 1.0
    heavy_fraction_min: float = 0.0
    heavy_fraction_max: float = 0.70
    aromatic_fraction_min: float = 0.0
    aromatic_fraction_max: float = 0.80
    metals_index_min: float = 0.0
    metals_index_max: float = 1.0
    coke_yield_max_pct: float = 8.0
    delta_coke_max_pct_cat: float = 1.20
    activity_min: float = 0.75
    wet_gas_max_pct: float = 25.0
    dry_gas_max_pct: float = 12.0
    co2_max_kg_per_100kg_feed: float = 40.0
    mass_balance_error_max_pct: float = 0.10
    strict_mode: bool = True


@dataclass
class ValidationIssue:
    """Single validation issue found in inputs or results."""

    field: str
    value: float
    lower: Optional[float]
    upper: Optional[float]
    severity: str
    message: str


@dataclass
class ValidationResult:
    """Full validation report for a case."""

    status: str
    issues: List[ValidationIssue] = field(default_factory=list)
    operational_score: float = 100.0

    @property
    def is_feasible(self) -> bool:
        """Return True when no severe industrial violation was detected."""
        return self.status in {"OK", "WARNING", "TIGHT"}

    def to_frame(self) -> pd.DataFrame:
        """Return issues as a pandas DataFrame."""
        return pd.DataFrame([asdict(issue) for issue in self.issues])


@dataclass
class SimulationResult:
    """Numerical result returned by the conservative FCC model."""

    history: pd.DataFrame
    final: Dict[str, float]
    mass_balance_error_pct: float
    energy_summary: Dict[str, float]
    regenerator_summary: Dict[str, float]
    validation: ValidationResult


@dataclass
class EconomicResult:
    """Economic evaluation for one simulated case."""

    profit_per_t_feed: float
    revenue_per_t_feed: float
    feed_cost_per_t_feed: float
    energy_cost_per_t_feed: float
    coke_penalty_per_t_feed: float
    co2_penalty_per_t_feed: float
    activity_penalty_per_t_feed: float
    severity_penalty_per_t_feed: float
    feasible: bool
    status: str


@dataclass
class OptimizationResult:
    """Grid optimization result."""

    all_cases: pd.DataFrame
    best_case: Dict[str, Any]
    feasible_cases: pd.DataFrame


@dataclass
class CalibrationResult:
    """Kinetic calibration output."""

    fitted_parameters: KineticParameters
    comparison: pd.DataFrame
    parameter_table: pd.DataFrame
    rmse_total: float
    rmse_by_lump: Dict[str, float]
    optimizer_used: str


@dataclass
class SensitivityResult:
    """Sensitivity and uncertainty output."""

    tornado: pd.DataFrame
    monte_carlo: pd.DataFrame
    summary: Dict[str, Any]


@dataclass
class ModelConfig:
    """Container for all model configurations."""

    zeolites: Dict[str, ZeoliteConfig]
    feed: FeedConfig
    economics: EconomicsConfig
    bounds: BoundsConfig
    kinetics: KineticParameters
    energy: RiserEnergyConfig
    regenerator: RegeneratorConfig


# =============================================================================
# Default data and JSON I/O
# =============================================================================

def default_zeolites() -> Dict[str, ZeoliteConfig]:
    """Return the default zeolite dictionary used by the simulator."""
    return {
        "FAU/Y": ZeoliteConfig(
            name="FAU/Y", pore_diameter_angstrom=7.4, acidity_index=0.70,
            metal_tolerance_index=0.72, coke_tendency_index=0.45,
            gasoline_selectivity_bias=0.86, diesel_selectivity_bias=0.62,
            lpg_selectivity_bias=0.48,
            description="Large-pore Y zeolite, classical FCC component, gasoline-oriented.",
        ),
        "MFI/ZSM-5": ZeoliteConfig(
            name="MFI/ZSM-5", pore_diameter_angstrom=5.5, acidity_index=0.88,
            metal_tolerance_index=0.82, coke_tendency_index=0.38,
            gasoline_selectivity_bias=0.55, diesel_selectivity_bias=0.38,
            lpg_selectivity_bias=0.95,
            description="Medium-pore ZSM-5, shape-selective, increases LPG/light olefins.",
        ),
        "BEA/Beta": ZeoliteConfig(
            name="BEA/Beta", pore_diameter_angstrom=6.7, acidity_index=0.76,
            metal_tolerance_index=0.76, coke_tendency_index=0.43,
            gasoline_selectivity_bias=0.78, diesel_selectivity_bias=0.70,
            lpg_selectivity_bias=0.56,
            description="Beta zeolite, intermediate behavior between Y and ZSM-5.",
        ),
        "Y+ZSM-5": ZeoliteConfig(
            name="Y+ZSM-5", pore_diameter_angstrom=6.4, acidity_index=0.80,
            metal_tolerance_index=0.78, coke_tendency_index=0.42,
            gasoline_selectivity_bias=0.74, diesel_selectivity_bias=0.50,
            lpg_selectivity_bias=0.78,
            description="Didactic mixture: Y supports gasoline, ZSM-5 increases LPG.",
        ),
    }


def default_config() -> ModelConfig:
    """Return a complete default configuration."""
    return ModelConfig(
        zeolites=default_zeolites(),
        feed=FeedConfig(),
        economics=EconomicsConfig(),
        bounds=BoundsConfig(),
        kinetics=KineticParameters(),
        energy=RiserEnergyConfig(),
        regenerator=RegeneratorConfig(),
    )


def _dataclass_from_mapping(cls: Any, data: Mapping[str, Any]) -> Any:
    """Create a dataclass instance, ignoring unknown fields and filling defaults."""
    defaults = asdict(cls()) if callable(cls) else {}
    valid = {field.name for field in dataclasses.fields(cls)}
    merged = {**defaults, **{key: value for key, value in data.items() if key in valid}}
    return cls(**merged)


def write_json(path: Path, data: Any) -> None:
    """Write JSON with UTF-8 encoding and stable indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)


def read_json(path: Path) -> Dict[str, Any]:
    """Read JSON and return a dictionary."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_default_config_files(config_dir: Path = DEFAULT_CONFIG_DIR) -> None:
    """Create editable JSON configuration files when they do not exist."""
    cfg = default_config()
    config_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "zeolites.json": {name: asdict(value) for name, value in cfg.zeolites.items()},
        "feed.json": asdict(cfg.feed),
        "economics.json": asdict(cfg.economics),
        "constraints.json": asdict(cfg.bounds),
        "kinetic_params.json": asdict(cfg.kinetics),
        "riser_energy.json": asdict(cfg.energy),
        "regenerator.json": asdict(cfg.regenerator),
        "metadata.json": {
            "application": APP_VERSION,
            "created_or_checked_at": _dt.datetime.now().isoformat(timespec="seconds"),
            "warning": "Educational phenomenological configuration. Validate before scientific or industrial use.",
        },
    }
    for filename, data in files.items():
        path = config_dir / filename
        if not path.exists():
            write_json(path, data)


def load_config(config_dir: Path = DEFAULT_CONFIG_DIR) -> ModelConfig:
    """Load configuration files, creating defaults when necessary."""
    ensure_default_config_files(config_dir)
    zeolite_raw = read_json(config_dir / "zeolites.json")
    zeolites = {
        name: ZeoliteConfig(**{**asdict(default_zeolites().get(name, next(iter(default_zeolites().values())))), **data, "name": data.get("name", name)})
        for name, data in zeolite_raw.items()
    }
    return ModelConfig(
        zeolites=zeolites,
        feed=_dataclass_from_mapping(FeedConfig, read_json(config_dir / "feed.json")),
        economics=_dataclass_from_mapping(EconomicsConfig, read_json(config_dir / "economics.json")),
        bounds=_dataclass_from_mapping(BoundsConfig, read_json(config_dir / "constraints.json")),
        kinetics=_dataclass_from_mapping(KineticParameters, read_json(config_dir / "kinetic_params.json")),
        energy=_dataclass_from_mapping(RiserEnergyConfig, read_json(config_dir / "riser_energy.json")),
        regenerator=_dataclass_from_mapping(RegeneratorConfig, read_json(config_dir / "regenerator.json")),
    )


def save_config(config: ModelConfig, config_dir: Path = DEFAULT_CONFIG_DIR) -> None:
    """Write a complete configuration package to *config_dir*."""
    config_dir.mkdir(parents=True, exist_ok=True)
    write_json(config_dir / "zeolites.json", {name: asdict(z) for name, z in config.zeolites.items()})
    write_json(config_dir / "feed.json", asdict(config.feed))
    write_json(config_dir / "economics.json", asdict(config.economics))
    write_json(config_dir / "constraints.json", asdict(config.bounds))
    write_json(config_dir / "kinetic_params.json", asdict(config.kinetics))
    write_json(config_dir / "riser_energy.json", asdict(config.energy))
    write_json(config_dir / "regenerator.json", asdict(config.regenerator))


# =============================================================================
# Validation and diagnostic utilities
# =============================================================================

def _range_issue(field_name: str, value: float, lower: float, upper: float, label: str) -> Optional[ValidationIssue]:
    """Return a validation issue when *value* is outside [lower, upper]."""
    if value < lower or value > upper:
        return ValidationIssue(
            field=field_name,
            value=float(value),
            lower=float(lower),
            upper=float(upper),
            severity="VIOLATED",
            message=f"{label} is outside the recommended industrial-like range [{lower}, {upper}].",
        )
    span = max(upper - lower, 1e-12)
    margin = min(value - lower, upper - value) / span
    if margin < 0.08:
        return ValidationIssue(
            field=field_name,
            value=float(value),
            lower=float(lower),
            upper=float(upper),
            severity="TIGHT",
            message=f"{label} is close to an operating bound.",
        )
    return None


def validate_inputs(conditions: OperatingConditions, feed: FeedConfig, bounds: BoundsConfig) -> ValidationResult:
    """Validate operating conditions and feed descriptors before simulation."""
    checks = [
        _range_issue("riser_temperature_c", conditions.riser_temperature_c, bounds.riser_temperature_min_c, bounds.riser_temperature_max_c, "Riser temperature"),
        _range_issue("regenerator_temperature_c", conditions.regenerator_temperature_c, bounds.regenerator_temperature_min_c, bounds.regenerator_temperature_max_c, "Regenerator temperature"),
        _range_issue("regenerated_catalyst_temperature_c", conditions.regenerated_catalyst_temperature_c, bounds.regenerated_catalyst_temperature_min_c, bounds.regenerated_catalyst_temperature_max_c, "Regenerated catalyst temperature"),
        _range_issue("residence_time_s", conditions.residence_time_s, bounds.residence_time_min_s, bounds.residence_time_max_s, "Residence time"),
        _range_issue("catalyst_to_oil_ratio", conditions.catalyst_to_oil_ratio, bounds.catalyst_to_oil_min, bounds.catalyst_to_oil_max, "Catalyst-to-oil ratio"),
        _range_issue("severity_index", conditions.severity_index, bounds.severity_min, bounds.severity_max, "Severity index"),
        _range_issue("heavy_fraction", feed.heavy_fraction, bounds.heavy_fraction_min, bounds.heavy_fraction_max, "Heavy/resid fraction"),
        _range_issue("aromatic_fraction", feed.aromatic_fraction, bounds.aromatic_fraction_min, bounds.aromatic_fraction_max, "Aromatic fraction"),
        _range_issue("metals_index", feed.metals_index, bounds.metals_index_min, bounds.metals_index_max, "Metals index"),
    ]
    issues = [issue for issue in checks if issue is not None]
    return _build_validation_result(issues)


def validate_outputs(final: Mapping[str, float], mass_error_pct: float, regenerator: Mapping[str, float], bounds: BoundsConfig) -> ValidationResult:
    """Validate simulated output quantities against industrial-like constraints."""
    wet_gas = float(final.get("lpg_pct", 0.0)) + float(final.get("dry_gas_pct", 0.0))
    checks: List[Optional[ValidationIssue]] = [
        _upper_issue("coke_yield_pct", final.get("coke_pct", 0.0), bounds.coke_yield_max_pct, "Coke yield"),
        _upper_issue("wet_gas_pct", wet_gas, bounds.wet_gas_max_pct, "Wet gas"),
        _upper_issue("dry_gas_pct", final.get("dry_gas_pct", 0.0), bounds.dry_gas_max_pct, "Dry gas"),
        _upper_issue("mass_balance_error_pct", abs(mass_error_pct), bounds.mass_balance_error_max_pct, "Mass balance error"),
        _upper_issue("delta_coke_pct_cat", regenerator.get("delta_coke_pct_cat", 0.0), bounds.delta_coke_max_pct_cat, "Delta coke on catalyst"),
        _upper_issue("co2_kg_per_100kg_feed", regenerator.get("co2_kg_per_100kg_feed", 0.0), bounds.co2_max_kg_per_100kg_feed, "CO2 emissions"),
        _lower_issue("activity_after_regeneration", regenerator.get("activity_after_regeneration", 1.0), bounds.activity_min, "Activity after regeneration"),
    ]
    issues = [issue for issue in checks if issue is not None]
    return _build_validation_result(issues)


def merge_validation(*results: ValidationResult) -> ValidationResult:
    """Merge multiple validation reports into one."""
    issues: List[ValidationIssue] = []
    for result in results:
        issues.extend(result.issues)
    return _build_validation_result(issues)


def _upper_issue(field_name: str, value: float, upper: float, label: str) -> Optional[ValidationIssue]:
    """Return a validation issue when an upper-only constraint is exceeded."""
    value = float(value)
    if value > upper:
        return ValidationIssue(field_name, value, None, upper, "VIOLATED", f"{label} exceeds the maximum allowed value.")
    if value > 0.90 * upper:
        return ValidationIssue(field_name, value, None, upper, "TIGHT", f"{label} is close to its maximum allowed value.")
    return None


def _lower_issue(field_name: str, value: float, lower: float, label: str) -> Optional[ValidationIssue]:
    """Return a validation issue when a lower-only constraint is violated."""
    value = float(value)
    if value < lower:
        return ValidationIssue(field_name, value, lower, None, "VIOLATED", f"{label} is below the minimum allowed value.")
    if value < 1.05 * lower:
        return ValidationIssue(field_name, value, lower, None, "TIGHT", f"{label} is close to its minimum allowed value.")
    return None


def _build_validation_result(issues: List[ValidationIssue]) -> ValidationResult:
    """Build validation status and score from issues."""
    score = 100.0
    status = "OK"
    for issue in issues:
        if issue.severity == "VIOLATED":
            score -= 25.0
            status = "INFEASIBLE"
        elif issue.severity == "TIGHT":
            score -= 8.0
            if status == "OK":
                status = "TIGHT"
        else:
            score -= 4.0
            if status == "OK":
                status = "WARNING"
    return ValidationResult(status=status, issues=issues, operational_score=max(score, 0.0))


def severity_label(severity_index: float) -> str:
    """Return a qualitative severity label."""
    if severity_index < 0.35:
        return "low"
    if severity_index < 0.60:
        return "moderate"
    if severity_index < 0.80:
        return "high"
    return "very high"


# =============================================================================
# FCC physics, math, and economics
# =============================================================================

def arrhenius_temperature_factor(temperature_c: float, reference_c: float, activation_energy_j_per_mol: float) -> float:
    """Return a dimensionless Arrhenius factor normalized at *reference_c*."""
    temperature_k = max(temperature_c + 273.15, 1.0)
    reference_k = max(reference_c + 273.15, 1.0)
    exponent = -activation_energy_j_per_mol / GAS_CONSTANT * (1.0 / temperature_k - 1.0 / reference_k)
    return float(np.exp(np.clip(exponent, -60.0, 60.0)))


def zeolite_rate_modifiers(zeolite: ZeoliteConfig, conditions: OperatingConditions) -> Dict[str, float]:
    """Return rate modifiers induced by zeolite and operating severity."""
    severity = np.clip(conditions.severity_index, 0.0, 1.0)
    return {
        "heavy_to_diesel": zeolite.diesel_selectivity_bias * (1.15 - 0.35 * severity),
        "heavy_to_gasoline": zeolite.gasoline_selectivity_bias,
        "heavy_to_lpg": zeolite.lpg_selectivity_bias * (0.70 + 0.80 * severity),
        "heavy_to_dry_gas": 0.70 + 0.75 * severity,
        "heavy_to_coke": zeolite.coke_tendency_index * (0.75 + 0.70 * severity),
        "diesel_to_gasoline": zeolite.gasoline_selectivity_bias * (0.85 + 0.50 * severity),
        "diesel_to_lpg": zeolite.lpg_selectivity_bias,
        "diesel_to_dry_gas": 0.70 + 0.75 * severity,
        "diesel_to_coke": zeolite.coke_tendency_index,
        "gasoline_to_lpg": zeolite.lpg_selectivity_bias * (0.75 + 0.90 * severity),
        "gasoline_to_dry_gas": 0.70 + 0.90 * severity,
        "gasoline_to_coke": zeolite.coke_tendency_index * (0.70 + 0.60 * severity),
    }


def effective_rate_constants(zeolite: ZeoliteConfig, conditions: OperatingConditions, kinetics: KineticParameters) -> Dict[str, float]:
    """Return effective rate constants for the conservative lumped model."""
    temperature_factor = arrhenius_temperature_factor(
        conditions.riser_temperature_c,
        kinetics.reference_temperature_c,
        kinetics.apparent_activation_energy_j_per_mol,
    )
    severity_factor = 0.55 + 0.90 * np.clip(conditions.severity_index, 0.0, 1.0)
    catalyst_factor = max(conditions.catalyst_to_oil_ratio, 0.0) / 6.0
    global_factor = temperature_factor * severity_factor * catalyst_factor
    modifiers = zeolite_rate_modifiers(zeolite, conditions)
    constants = {}
    for name in calibration_parameter_names(include_activation=False):
        constants[name] = max(getattr(kinetics, name), 0.0) * max(modifiers.get(name, 1.0), 0.0) * global_factor
    return constants


def calibration_parameter_names(include_activation: bool = True) -> List[str]:
    """Return names of kinetic parameters adjustable during calibration."""
    names = [
        "heavy_to_diesel", "heavy_to_gasoline", "heavy_to_lpg", "heavy_to_dry_gas", "heavy_to_coke",
        "diesel_to_gasoline", "diesel_to_lpg", "diesel_to_dry_gas", "diesel_to_coke",
        "gasoline_to_lpg", "gasoline_to_dry_gas", "gasoline_to_coke", "deactivation_by_coke",
    ]
    if include_activation:
        names.append("apparent_activation_energy_j_per_mol")
    return names


def lumped_derivatives(mass: np.ndarray, constants: Mapping[str, float], kinetics: KineticParameters) -> np.ndarray:
    """Return mass derivatives for H/D/G/L/S/C in kg per second.

    The state vector is [heavy, diesel, gasoline, lpg, dry_gas, coke]. The model
    is conservative: all reaction losses from one lump appear in another lump.
    """
    heavy, diesel, gasoline, lpg, dry_gas, coke = np.maximum(mass, 0.0)
    initial_basis = max(np.sum(mass), 1e-12)
    coke_fraction = coke / initial_basis
    activity = math.exp(-max(kinetics.deactivation_by_coke, 0.0) * coke_fraction)

    r_hd = activity * constants["heavy_to_diesel"] * heavy
    r_hg = activity * constants["heavy_to_gasoline"] * heavy
    r_hl = activity * constants["heavy_to_lpg"] * heavy
    r_hs = activity * constants["heavy_to_dry_gas"] * heavy
    r_hc = activity * constants["heavy_to_coke"] * heavy

    r_dg = activity * constants["diesel_to_gasoline"] * diesel
    r_dl = activity * constants["diesel_to_lpg"] * diesel
    r_ds = activity * constants["diesel_to_dry_gas"] * diesel
    r_dc = activity * constants["diesel_to_coke"] * diesel

    r_gl = activity * constants["gasoline_to_lpg"] * gasoline
    r_gs = activity * constants["gasoline_to_dry_gas"] * gasoline
    r_gc = activity * constants["gasoline_to_coke"] * gasoline

    return np.array([
        -(r_hd + r_hg + r_hl + r_hs + r_hc),
        r_hd - (r_dg + r_dl + r_ds + r_dc),
        r_hg + r_dg - (r_gl + r_gs + r_gc),
        r_hl + r_dl + r_gl,
        r_hs + r_ds + r_gs,
        r_hc + r_dc + r_gc,
    ], dtype=float)


def rk4_step(function: Callable[[np.ndarray], np.ndarray], state: np.ndarray, step_size: float) -> np.ndarray:
    """Advance one fourth-order Runge-Kutta step."""
    k1 = function(state)
    k2 = function(state + 0.5 * step_size * k1)
    k3 = function(state + 0.5 * step_size * k2)
    k4 = function(state + step_size * k3)
    return state + step_size * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


def estimate_riser_energy(
    final: Mapping[str, float],
    conditions: OperatingConditions,
    feed: FeedConfig,
    energy: RiserEnergyConfig,
    basis_kg: float = 100.0,
) -> Dict[str, float]:
    """Return a simplified riser energy summary."""
    converted_kg = basis_kg - float(final.get("heavy_kg", 0.0))
    sensible_from_catalyst = (
        conditions.catalyst_to_oil_ratio * basis_kg
        * energy.catalyst_heat_capacity_kj_per_kg_k
        * max(conditions.regenerated_catalyst_temperature_c - conditions.riser_temperature_c, 0.0)
    )
    feed_heating = basis_kg * energy.oil_heat_capacity_kj_per_kg_k * max(conditions.riser_temperature_c - feed.feed_temperature_c, 0.0)
    vaporization = basis_kg * energy.vaporization_heat_kj_per_kg_feed
    reaction_heat = converted_kg * energy.cracking_heat_kj_per_kg_converted
    gross_duty = feed_heating + vaporization + reaction_heat
    heat_loss = energy.heat_loss_fraction * max(sensible_from_catalyst, gross_duty)
    net_heat_balance = sensible_from_catalyst - gross_duty - heat_loss
    effective_heat_capacity = max(
        energy.effective_thermal_mass_multiplier * basis_kg * (energy.oil_heat_capacity_kj_per_kg_k + conditions.catalyst_to_oil_ratio * energy.catalyst_heat_capacity_kj_per_kg_k),
        1e-9,
    )
    outlet_temperature_c = conditions.riser_temperature_c + net_heat_balance / effective_heat_capacity
    return {
        "sensible_heat_from_catalyst_kj": float(sensible_from_catalyst),
        "feed_heating_kj": float(feed_heating),
        "vaporization_kj": float(vaporization),
        "reaction_heat_kj": float(reaction_heat),
        "heat_loss_kj": float(heat_loss),
        "net_heat_balance_kj": float(net_heat_balance),
        "estimated_outlet_temperature_c": float(outlet_temperature_c),
        "converted_kg_per_100kg_feed": float(converted_kg),
    }


def estimate_regenerator(
    final: Mapping[str, float],
    conditions: OperatingConditions,
    regenerator: RegeneratorConfig,
    basis_kg: float = 100.0,
) -> Dict[str, float]:
    """Estimate coke burn, CO2, heat release, and regenerated catalyst state."""
    coke_kg = float(final.get("coke_kg", 0.0))
    catalyst_kg = max(conditions.catalyst_to_oil_ratio * basis_kg, 1e-9)
    coke_on_spent_catalyst_pct = 100.0 * coke_kg / catalyst_kg
    burned_coke_kg = coke_kg * np.clip(regenerator.coke_burn_fraction, 0.0, 1.0)
    remaining_coke_kg = max(coke_kg - burned_coke_kg, 0.0)
    delta_coke_pct_cat = 100.0 * burned_coke_kg / catalyst_kg
    co2_kg = burned_coke_kg * 3.67 * np.clip(regenerator.co2_selectivity, 0.0, 1.0)
    heat_release_kj = burned_coke_kg * regenerator.coke_combustion_heat_kj_per_kg_coke
    usable_heat_kj = heat_release_kj * (1.0 - np.clip(regenerator.regenerator_heat_loss_fraction, 0.0, 0.95))
    catalyst_heat_capacity_kj_per_k = catalyst_kg * 1.10
    catalyst_temperature_rise_c = usable_heat_kj / max(catalyst_heat_capacity_kj_per_k, 1e-9)
    estimated_regenerated_catalyst_temperature_c = conditions.regenerator_temperature_c + 0.35 * catalyst_temperature_rise_c
    afterburn_index = regenerator.afterburn_sensitivity * max(0.0, conditions.oxygen_excess_fraction - 0.10) * max(0.0, 1.0 - regenerator.co2_selectivity)
    activity_after_regeneration = math.exp(-0.15 * remaining_coke_kg / max(basis_kg, 1e-9)) * math.exp(-regenerator.irreversible_deactivation_per_cycle)
    return {
        "coke_on_spent_catalyst_pct": float(coke_on_spent_catalyst_pct),
        "burned_coke_kg_per_100kg_feed": float(burned_coke_kg),
        "remaining_coke_kg_per_100kg_feed": float(remaining_coke_kg),
        "delta_coke_pct_cat": float(delta_coke_pct_cat),
        "co2_kg_per_100kg_feed": float(co2_kg),
        "combustion_heat_kj": float(heat_release_kj),
        "usable_combustion_heat_kj": float(usable_heat_kj),
        "estimated_regenerated_catalyst_temperature_c": float(estimated_regenerated_catalyst_temperature_c),
        "afterburn_index": float(afterburn_index),
        "activity_after_regeneration": float(activity_after_regeneration),
    }


def simulate_conservative_fcc(
    config: ModelConfig,
    conditions: OperatingConditions,
    basis_kg: float = 100.0,
    time_steps: int = 320,
) -> SimulationResult:
    """Run the conservative H/D/G/L/S/C FCC model.

    This function is intentionally GUI-independent. It returns a complete
    SimulationResult with history, final yields, energy, regenerator estimates,
    mass-balance audit, and validation.
    """
    if conditions.zeolite_name not in config.zeolites:
        raise KeyError(f"Unknown zeolite: {conditions.zeolite_name}")
    input_validation = validate_inputs(conditions, config.feed, config.bounds)
    zeolite = config.zeolites[conditions.zeolite_name]
    constants = effective_rate_constants(zeolite, conditions, config.kinetics)
    fractions = config.feed.normalized_lumps()
    mass = np.array([
        fractions["heavy"] * basis_kg,
        fractions["diesel"] * basis_kg,
        fractions["gasoline"] * basis_kg,
        fractions["lpg"] * basis_kg,
        fractions["dry_gas"] * basis_kg,
        fractions["coke"] * basis_kg,
    ], dtype=float)
    initial_total = float(np.sum(mass))
    residence_time = max(float(conditions.residence_time_s), 1e-9)
    time_grid = np.linspace(0.0, residence_time, max(int(time_steps), 4))
    rows: List[Dict[str, float]] = []

    def derivative(state: np.ndarray) -> np.ndarray:
        return lumped_derivatives(state, constants, config.kinetics)

    for index, current_time in enumerate(time_grid):
        heavy, diesel, gasoline, lpg, dry_gas, coke = np.maximum(mass, 0.0)
        total = heavy + diesel + gasoline + lpg + dry_gas + coke
        activity = math.exp(-config.kinetics.deactivation_by_coke * coke / max(initial_total, 1e-12))
        rows.append({
            "time_s": float(current_time),
            "heavy_kg": float(heavy),
            "diesel_kg": float(diesel),
            "gasoline_kg": float(gasoline),
            "lpg_kg": float(lpg),
            "dry_gas_kg": float(dry_gas),
            "coke_kg": float(coke),
            "total_mass_kg": float(total),
            "activity": float(activity),
        })
        if index < len(time_grid) - 1:
            dt = float(time_grid[index + 1] - current_time)
            mass = rk4_step(derivative, mass, dt)
            mass = np.maximum(mass, 0.0)

    history = pd.DataFrame(rows)
    final_row = history.iloc[-1].to_dict()
    final_total = float(final_row["total_mass_kg"])
    mass_balance_error_pct = 100.0 * (final_total - initial_total) / max(initial_total, 1e-12)
    final = {
        **final_row,
        "conversion_pct": float(100.0 * (initial_total - final_row["heavy_kg"]) / max(initial_total, 1e-12)),
        "diesel_pct": float(100.0 * final_row["diesel_kg"] / max(initial_total, 1e-12)),
        "gasoline_pct": float(100.0 * final_row["gasoline_kg"] / max(initial_total, 1e-12)),
        "lpg_pct": float(100.0 * final_row["lpg_kg"] / max(initial_total, 1e-12)),
        "dry_gas_pct": float(100.0 * final_row["dry_gas_kg"] / max(initial_total, 1e-12)),
        "coke_pct": float(100.0 * final_row["coke_kg"] / max(initial_total, 1e-12)),
        "residue_heavy_pct": float(100.0 * final_row["heavy_kg"] / max(initial_total, 1e-12)),
    }
    energy_summary = estimate_riser_energy(final, conditions, config.feed, config.energy, basis_kg=basis_kg)
    regenerator_summary = estimate_regenerator(final, conditions, config.regenerator, basis_kg=basis_kg)
    output_validation = validate_outputs(final, mass_balance_error_pct, regenerator_summary, config.bounds)
    validation = merge_validation(input_validation, output_validation)
    return SimulationResult(
        history=history,
        final=final,
        mass_balance_error_pct=float(mass_balance_error_pct),
        energy_summary=energy_summary,
        regenerator_summary=regenerator_summary,
        validation=validation,
    )


def evaluate_economics(
    config: ModelConfig,
    simulation: SimulationResult,
    conditions: OperatingConditions,
) -> EconomicResult:
    """Evaluate didactic profit from simulated yields."""
    econ = config.economics
    final = simulation.final
    revenue = (
        final["lpg_pct"] * econ.lpg_price_per_t
        + final["gasoline_pct"] * econ.gasoline_price_per_t
        + final["diesel_pct"] * econ.diesel_price_per_t
        + final["dry_gas_pct"] * econ.dry_gas_price_per_t
    ) / 100.0
    feed_cost = econ.feed_cost_per_t
    energy_cost = econ.energy_cost_per_t_feed * (
        0.35
        + 0.65 * (conditions.riser_temperature_c - 480.0) / max(560.0 - 480.0, 1e-9)
        + 0.10 * max(conditions.catalyst_to_oil_ratio - 6.0, 0.0) / 6.0
    )
    coke_penalty = econ.coke_penalty_per_t_coke * final["coke_pct"] / 100.0
    co2_penalty = econ.co2_penalty_per_t_co2 * simulation.regenerator_summary["co2_kg_per_100kg_feed"] / 100.0
    activity_penalty = econ.activity_loss_penalty * max(0.0, 1.0 - simulation.regenerator_summary["activity_after_regeneration"])
    severity_penalty = econ.severity_penalty_factor * conditions.severity_index ** 2
    profit = revenue - feed_cost - energy_cost - coke_penalty - co2_penalty - activity_penalty - severity_penalty
    feasible = simulation.validation.is_feasible if config.bounds.strict_mode else True
    return EconomicResult(
        profit_per_t_feed=float(profit),
        revenue_per_t_feed=float(revenue),
        feed_cost_per_t_feed=float(feed_cost),
        energy_cost_per_t_feed=float(energy_cost),
        coke_penalty_per_t_feed=float(coke_penalty),
        co2_penalty_per_t_feed=float(co2_penalty),
        activity_penalty_per_t_feed=float(activity_penalty),
        severity_penalty_per_t_feed=float(severity_penalty),
        feasible=bool(feasible),
        status=simulation.validation.status,
    )


def run_grid_optimization(config: ModelConfig) -> OptimizationResult:
    """Run a compact grid optimization across catalysts and operating variables."""
    rows: List[Dict[str, Any]] = []
    for zeolite_name in config.zeolites:
        for temperature in [490.0, 505.0, 520.0, 535.0, 550.0]:
            for residence_time in [2.0, 3.0, 4.0, 5.0]:
                for catalyst_to_oil in [4.0, 6.0, 8.0, 10.0]:
                    for severity in [0.35, 0.50, 0.65, 0.80]:
                        conditions = OperatingConditions(
                            zeolite_name=zeolite_name,
                            riser_temperature_c=temperature,
                            residence_time_s=residence_time,
                            catalyst_to_oil_ratio=catalyst_to_oil,
                            severity_index=severity,
                            regenerated_catalyst_temperature_c=700.0,
                            regenerator_temperature_c=690.0,
                            catalyst_circulation_kg_per_kg_feed=catalyst_to_oil,
                        )
                        simulation = simulate_conservative_fcc(config, conditions, time_steps=160)
                        economics = evaluate_economics(config, simulation, conditions)
                        rows.append({
                            "zeolite": zeolite_name,
                            "riser_temperature_c": temperature,
                            "residence_time_s": residence_time,
                            "catalyst_to_oil_ratio": catalyst_to_oil,
                            "severity_index": severity,
                            "severity_label": severity_label(severity),
                            "profit_per_t_feed": economics.profit_per_t_feed,
                            "feasible": economics.feasible,
                            "status": economics.status,
                            "operational_score": simulation.validation.operational_score,
                            "conversion_pct": simulation.final["conversion_pct"],
                            "gasoline_pct": simulation.final["gasoline_pct"],
                            "diesel_pct": simulation.final["diesel_pct"],
                            "lpg_pct": simulation.final["lpg_pct"],
                            "dry_gas_pct": simulation.final["dry_gas_pct"],
                            "coke_pct": simulation.final["coke_pct"],
                            "co2_kg_per_100kg_feed": simulation.regenerator_summary["co2_kg_per_100kg_feed"],
                            "mass_balance_error_pct": simulation.mass_balance_error_pct,
                        })
    all_cases = pd.DataFrame(rows).sort_values("profit_per_t_feed", ascending=False).reset_index(drop=True)
    feasible_cases = all_cases[all_cases["feasible"]].copy()
    if len(feasible_cases) > 0:
        best_case = feasible_cases.iloc[0].to_dict()
    else:
        best_case = all_cases.iloc[0].to_dict()
    return OptimizationResult(all_cases=all_cases, best_case=best_case, feasible_cases=feasible_cases)


# =============================================================================
# Calibration and uncertainty
# =============================================================================

def create_synthetic_calibration_dataset(
    config: ModelConfig,
    noise_pct: float = 1.5,
    seed: int = 7,
) -> pd.DataFrame:
    """Create a synthetic dataset for testing kinetic calibration."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float]] = []
    for temperature in [500.0, 520.0, 540.0]:
        for residence_time in [2.0, 3.5, 5.0]:
            for catalyst_to_oil in [4.0, 6.0, 8.0]:
                severity = 0.35 + 0.45 * rng.random()
                conditions = OperatingConditions(
                    zeolite_name="FAU/Y",
                    riser_temperature_c=temperature,
                    residence_time_s=residence_time,
                    catalyst_to_oil_ratio=catalyst_to_oil,
                    severity_index=float(severity),
                )
                result = simulate_conservative_fcc(config, conditions, time_steps=180)
                row = {
                    "zeolite": conditions.zeolite_name,
                    "riser_temperature_c": temperature,
                    "residence_time_s": residence_time,
                    "catalyst_to_oil_ratio": catalyst_to_oil,
                    "severity_index": float(severity),
                }
                for output_name, final_key in calibration_output_mapping().items():
                    value = result.final[final_key]
                    noisy = max(0.0, value * (1.0 + rng.normal(0.0, noise_pct / 100.0)))
                    row[output_name] = float(noisy)
                rows.append(row)
    return pd.DataFrame(rows)


def calibration_output_mapping() -> Dict[str, str]:
    """Return calibration CSV column names mapped to simulation final keys."""
    return {
        "heavy_kg": "heavy_kg",
        "diesel_kg": "diesel_kg",
        "gasoline_kg": "gasoline_kg",
        "lpg_kg": "lpg_kg",
        "dry_gas_kg": "dry_gas_kg",
        "coke_kg": "coke_kg",
    }


def calibrate_kinetics(config: ModelConfig, data: pd.DataFrame) -> CalibrationResult:
    """Fit effective kinetic parameters against experimental or synthetic data."""
    required_columns = [
        "zeolite", "riser_temperature_c", "residence_time_s", "catalyst_to_oil_ratio", "severity_index",
        *calibration_output_mapping().keys(),
    ]
    missing = [column for column in required_columns if column not in data.columns]
    if missing:
        raise ValueError(f"Calibration dataset is missing columns: {missing}")

    parameter_names = calibration_parameter_names(include_activation=False)
    initial_vector = np.array([getattr(config.kinetics, name) for name in parameter_names], dtype=float)
    lower_bounds = np.full_like(initial_vector, 1e-5)
    upper_bounds = initial_vector * 8.0 + 1e-4

    def residuals(vector: np.ndarray) -> np.ndarray:
        kinetics = config.kinetics.with_vector(vector)
        local_config = dataclasses.replace(config, kinetics=kinetics)
        residual_values: List[float] = []
        for _, row in data.iterrows():
            conditions = OperatingConditions(
                zeolite_name=str(row["zeolite"]),
                riser_temperature_c=float(row["riser_temperature_c"]),
                residence_time_s=float(row["residence_time_s"]),
                catalyst_to_oil_ratio=float(row["catalyst_to_oil_ratio"]),
                severity_index=float(row["severity_index"]),
            )
            result = simulate_conservative_fcc(local_config, conditions, time_steps=160)
            for observed_column, final_key in calibration_output_mapping().items():
                scale = max(float(row[observed_column]), 1.0)
                residual_values.append((result.final[final_key] - float(row[observed_column])) / scale)
        return np.array(residual_values, dtype=float)

    if SCIPY_AVAILABLE:
        solution = least_squares(residuals, initial_vector, bounds=(lower_bounds, upper_bounds), max_nfev=180)
        fitted_vector = solution.x
        optimizer_used = "scipy.optimize.least_squares"
    else:
        fitted_vector = _fallback_random_search(residuals, initial_vector, lower_bounds, upper_bounds, seed=9)
        optimizer_used = "internal random-search fallback"

    fitted_kinetics = config.kinetics.with_vector(fitted_vector)
    fitted_config = dataclasses.replace(config, kinetics=fitted_kinetics)
    comparison_rows: List[Dict[str, float]] = []
    errors_by_lump: Dict[str, List[float]] = {name: [] for name in calibration_output_mapping()}
    for _, row in data.iterrows():
        conditions = OperatingConditions(
            zeolite_name=str(row["zeolite"]),
            riser_temperature_c=float(row["riser_temperature_c"]),
            residence_time_s=float(row["residence_time_s"]),
            catalyst_to_oil_ratio=float(row["catalyst_to_oil_ratio"]),
            severity_index=float(row["severity_index"]),
        )
        result = simulate_conservative_fcc(fitted_config, conditions, time_steps=200)
        base = {key: row[key] for key in ["zeolite", "riser_temperature_c", "residence_time_s", "catalyst_to_oil_ratio", "severity_index"]}
        for observed_column, final_key in calibration_output_mapping().items():
            observed = float(row[observed_column])
            predicted = float(result.final[final_key])
            base[f"observed_{observed_column}"] = observed
            base[f"predicted_{observed_column}"] = predicted
            errors_by_lump[observed_column].append(predicted - observed)
        comparison_rows.append(base)

    comparison = pd.DataFrame(comparison_rows)
    parameter_table = pd.DataFrame({
        "parameter": parameter_names,
        "initial": initial_vector,
        "fitted": fitted_vector,
        "ratio": fitted_vector / np.maximum(initial_vector, 1e-12),
    })
    rmse_by_lump = {key: float(np.sqrt(np.mean(np.square(values)))) for key, values in errors_by_lump.items()}
    rmse_total = float(np.sqrt(np.mean([value ** 2 for values in errors_by_lump.values() for value in values])))
    return CalibrationResult(
        fitted_parameters=fitted_kinetics,
        comparison=comparison,
        parameter_table=parameter_table,
        rmse_total=rmse_total,
        rmse_by_lump=rmse_by_lump,
        optimizer_used=optimizer_used,
    )


def _fallback_random_search(
    residual_function: Callable[[np.ndarray], np.ndarray],
    initial_vector: np.ndarray,
    lower_bounds: np.ndarray,
    upper_bounds: np.ndarray,
    seed: int = 9,
    iterations: int = 220,
) -> np.ndarray:
    """Small random-search fallback used when SciPy is unavailable."""
    rng = np.random.default_rng(seed)
    best = initial_vector.copy()
    best_score = float(np.sum(residual_function(best) ** 2))
    for iteration in range(iterations):
        scale = max(0.05, 0.55 * (1.0 - iteration / max(iterations, 1)))
        candidate = best * np.exp(rng.normal(0.0, scale, size=best.shape))
        candidate = np.clip(candidate, lower_bounds, upper_bounds)
        score = float(np.sum(residual_function(candidate) ** 2))
        if score < best_score:
            best = candidate
            best_score = score
    return best


def run_sensitivity_and_uncertainty(config: ModelConfig, base_conditions: OperatingConditions, samples: int = 300, seed: int = 11) -> SensitivityResult:
    """Run local tornado sensitivity and Monte Carlo economic uncertainty."""
    base_simulation = simulate_conservative_fcc(config, base_conditions, time_steps=220)
    base_economics = evaluate_economics(config, base_simulation, base_conditions)
    variations = {
        "riser_temperature_c": 10.0,
        "residence_time_s": max(0.5, 0.20 * base_conditions.residence_time_s),
        "catalyst_to_oil_ratio": max(0.5, 0.20 * base_conditions.catalyst_to_oil_ratio),
        "severity_index": 0.10,
        "gasoline_price_per_t": 0.15 * config.economics.gasoline_price_per_t,
        "diesel_price_per_t": 0.15 * config.economics.diesel_price_per_t,
        "co2_penalty_per_t_co2": 0.30 * config.economics.co2_penalty_per_t_co2,
    }
    tornado_rows: List[Dict[str, float]] = []
    for parameter, delta in variations.items():
        values = []
        for sign in [-1.0, 1.0]:
            varied_conditions = dataclasses.replace(base_conditions)
            varied_economics = dataclasses.replace(config.economics)
            if hasattr(varied_conditions, parameter):
                setattr(varied_conditions, parameter, getattr(varied_conditions, parameter) + sign * delta)
                varied_conditions.severity_index = float(np.clip(varied_conditions.severity_index, 0.0, 1.0))
            elif hasattr(varied_economics, parameter):
                setattr(varied_economics, parameter, max(0.0, getattr(varied_economics, parameter) + sign * delta))
            varied_config = dataclasses.replace(config, economics=varied_economics)
            varied_simulation = simulate_conservative_fcc(varied_config, varied_conditions, time_steps=180)
            varied_economics_result = evaluate_economics(varied_config, varied_simulation, varied_conditions)
            values.append(varied_economics_result.profit_per_t_feed)
        tornado_rows.append({
            "parameter": parameter,
            "low_case_profit": min(values),
            "high_case_profit": max(values),
            "base_profit": base_economics.profit_per_t_feed,
            "absolute_impact": max(abs(values[0] - base_economics.profit_per_t_feed), abs(values[1] - base_economics.profit_per_t_feed)),
        })
    tornado = pd.DataFrame(tornado_rows).sort_values("absolute_impact", ascending=False)

    rng = np.random.default_rng(seed)
    mc_rows: List[Dict[str, Any]] = []
    zeolite_winners: Dict[str, int] = {name: 0 for name in config.zeolites}
    for _ in range(max(int(samples), 10)):
        uncertain_economics = dataclasses.replace(
            config.economics,
            gasoline_price_per_t=_triangular(rng, 0.82, 1.00, 1.18) * config.economics.gasoline_price_per_t,
            diesel_price_per_t=_triangular(rng, 0.85, 1.00, 1.15) * config.economics.diesel_price_per_t,
            lpg_price_per_t=_triangular(rng, 0.80, 1.00, 1.25) * config.economics.lpg_price_per_t,
            feed_cost_per_t=_triangular(rng, 0.88, 1.00, 1.16) * config.economics.feed_cost_per_t,
            co2_penalty_per_t_co2=_triangular(rng, 0.60, 1.00, 1.80) * config.economics.co2_penalty_per_t_co2,
            energy_cost_per_t_feed=_triangular(rng, 0.80, 1.00, 1.30) * config.economics.energy_cost_per_t_feed,
        )
        uncertain_config = dataclasses.replace(config, economics=uncertain_economics)
        best_profit = -1e30
        best_zeolite = None
        for zeolite_name in config.zeolites:
            conditions = dataclasses.replace(base_conditions, zeolite_name=zeolite_name)
            simulation = simulate_conservative_fcc(uncertain_config, conditions, time_steps=150)
            economics_result = evaluate_economics(uncertain_config, simulation, conditions)
            if economics_result.profit_per_t_feed > best_profit:
                best_profit = economics_result.profit_per_t_feed
                best_zeolite = zeolite_name
        if best_zeolite is not None:
            zeolite_winners[best_zeolite] += 1
        mc_rows.append({"profit_per_t_feed": best_profit, "best_zeolite": best_zeolite})
    monte_carlo = pd.DataFrame(mc_rows)
    summary = {
        "base_profit_per_t_feed": base_economics.profit_per_t_feed,
        "mean_profit_per_t_feed": float(monte_carlo["profit_per_t_feed"].mean()),
        "p5_profit_per_t_feed": float(monte_carlo["profit_per_t_feed"].quantile(0.05)),
        "p50_profit_per_t_feed": float(monte_carlo["profit_per_t_feed"].quantile(0.50)),
        "p95_profit_per_t_feed": float(monte_carlo["profit_per_t_feed"].quantile(0.95)),
        "negative_profit_risk_pct": float(100.0 * (monte_carlo["profit_per_t_feed"] < 0.0).mean()),
        "zeolite_winner_probability_pct": {key: 100.0 * value / len(monte_carlo) for key, value in zeolite_winners.items()},
    }
    return SensitivityResult(tornado=tornado, monte_carlo=monte_carlo, summary=summary)


def _triangular(rng: np.random.Generator, left: float, mode: float, right: float) -> float:
    """Sample a triangular multiplier."""
    return float(rng.triangular(left, mode, right))


# =============================================================================
# Reports and exports
# =============================================================================

def timestamped_folder(prefix: str, root: Path = DEFAULT_RESULTS_DIR) -> Path:
    """Create and return a timestamped result folder."""
    root.mkdir(parents=True, exist_ok=True)
    folder = root / f"{prefix}_{_dt.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def build_technical_report(
    config: ModelConfig,
    conditions: OperatingConditions,
    simulation: SimulationResult,
    economics: EconomicResult,
    optimization: Optional[OptimizationResult] = None,
    calibration: Optional[CalibrationResult] = None,
    sensitivity: Optional[SensitivityResult] = None,
) -> str:
    """Build an English plain-text technical report."""
    lines: List[str] = []
    lines.append(APP_VERSION)
    lines.append("=" * len(APP_VERSION))
    lines.append(f"Generated at: {_dt.datetime.now().isoformat(timespec='seconds')}")
    lines.append("")
    lines.append("Important model disclaimer")
    lines.append("--------------------------")
    lines.append("This simulator is a phenomenological educational model. It is useful for teaching trends, software architecture, and preliminary scenario reasoning. It is not a refinery-grade FCC simulator and must not be used for industrial design or operations without calibration and validation against trusted data.")
    lines.append("")
    lines.append("Operating case")
    lines.append("--------------")
    for key, value in asdict(conditions).items():
        lines.append(f"{key}: {value}")
    lines.append(f"severity_label: {severity_label(conditions.severity_index)}")
    lines.append("")
    lines.append("Feed description")
    lines.append("----------------")
    for key, value in asdict(config.feed).items():
        lines.append(f"{key}: {value}")
    lines.append("")
    lines.append("Final yields and mass audit")
    lines.append("---------------------------")
    for key in ["conversion_pct", "residue_heavy_pct", "diesel_pct", "gasoline_pct", "lpg_pct", "dry_gas_pct", "coke_pct"]:
        lines.append(f"{key}: {simulation.final.get(key, float('nan')):.4f}")
    lines.append(f"mass_balance_error_pct: {simulation.mass_balance_error_pct:.8f}")
    lines.append("")
    lines.append("Riser energy summary")
    lines.append("--------------------")
    for key, value in simulation.energy_summary.items():
        lines.append(f"{key}: {value:.4f}")
    lines.append("")
    lines.append("Regenerator summary")
    lines.append("-------------------")
    for key, value in simulation.regenerator_summary.items():
        lines.append(f"{key}: {value:.4f}")
    lines.append("")
    lines.append("Industrial validation")
    lines.append("---------------------")
    lines.append(f"status: {simulation.validation.status}")
    lines.append(f"operational_score: {simulation.validation.operational_score:.2f}")
    if simulation.validation.issues:
        for issue in simulation.validation.issues:
            lines.append(f"- {issue.severity}: {issue.field} = {issue.value}; {issue.message}")
    else:
        lines.append("No validation issues detected.")
    lines.append("")
    lines.append("Economics")
    lines.append("---------")
    for key, value in asdict(economics).items():
        lines.append(f"{key}: {value}")

    if optimization is not None:
        lines.append("")
        lines.append("Optimization summary")
        lines.append("--------------------")
        lines.append(f"all_cases: {len(optimization.all_cases)}")
        lines.append(f"feasible_cases: {len(optimization.feasible_cases)}")
        for key, value in optimization.best_case.items():
            lines.append(f"best_{key}: {value}")

    if calibration is not None:
        lines.append("")
        lines.append("Kinetic calibration")
        lines.append("-------------------")
        lines.append(f"optimizer_used: {calibration.optimizer_used}")
        lines.append(f"rmse_total: {calibration.rmse_total:.6f}")
        for key, value in calibration.rmse_by_lump.items():
            lines.append(f"rmse_{key}: {value:.6f}")

    if sensitivity is not None:
        lines.append("")
        lines.append("Sensitivity and uncertainty")
        lines.append("---------------------------")
        for key, value in sensitivity.summary.items():
            lines.append(f"{key}: {value}")

    lines.append("")
    lines.append("Recommended interpretation")
    lines.append("--------------------------")
    lines.append("Use this result to compare trends and teach FCC trade-offs. A technically defensible industrial study would require feed assays, MAT/ACE or pilot data, catalyst characterization, regenerator gas data, unit constraints, and economic values from the specific refinery context.")
    return "\n".join(lines)


def report_to_html(report_text: str) -> str:
    """Convert the plain-text report into a simple HTML document."""
    escaped = html.escape(report_text)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(APP_VERSION)}</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 2rem; line-height: 1.45; }}
pre {{ white-space: pre-wrap; background: #f6f7f8; padding: 1rem; border-radius: 8px; }}
</style>
</head>
<body>
<pre>{escaped}</pre>
</body>
</html>
"""


def save_case_package(
    folder: Path,
    config: ModelConfig,
    conditions: OperatingConditions,
    simulation: SimulationResult,
    economics: EconomicResult,
    report_text: str,
) -> None:
    """Save a reproducible case package with CSV, JSON, TXT, and HTML outputs."""
    folder.mkdir(parents=True, exist_ok=True)
    simulation.history.to_csv(folder / "lumped_history.csv", index=False, encoding="utf-8")
    if simulation.validation.issues:
        simulation.validation.to_frame().to_csv(folder / "validation_issues.csv", index=False, encoding="utf-8")
    write_json(folder / "conditions.json", asdict(conditions))
    write_json(folder / "final_yields.json", simulation.final)
    write_json(folder / "energy_summary.json", simulation.energy_summary)
    write_json(folder / "regenerator_summary.json", simulation.regenerator_summary)
    write_json(folder / "economics.json", asdict(economics))
    (folder / "technical_report.txt").write_text(report_text, encoding="utf-8")
    (folder / "technical_report.html").write_text(report_to_html(report_text), encoding="utf-8")


# =============================================================================
# Convenience function for CLI/tests
# =============================================================================

def run_default_case(config_dir: Path = DEFAULT_CONFIG_DIR) -> Tuple[ModelConfig, OperatingConditions, SimulationResult, EconomicResult, str]:
    """Load configuration, run the default case, and return core outputs."""
    config = load_config(config_dir)
    conditions = OperatingConditions()
    simulation = simulate_conservative_fcc(config, conditions)
    economics = evaluate_economics(config, simulation, conditions)
    report = build_technical_report(config, conditions, simulation, economics)
    return config, conditions, simulation, economics, report


if __name__ == "__main__":
    cfg, cond, sim, econ, rep = run_default_case()
    output_folder = timestamped_folder("default_case")
    save_case_package(output_folder, cfg, cond, sim, econ, rep)
    print(rep)
    print(f"\nSaved default case to: {output_folder.resolve()}")

# -*- coding: utf-8 -*-
"""
FCC-ZeoLab v3.0-rc4 — Tkinter application layer.

This file contains the graphical interface only. The scientific core is located
in fcc_core.py and can be imported independently from Jupyter, scripts, unit
tests, or future web applications.
"""
from __future__ import annotations

import dataclasses
import os
import traceback
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from fcc_core import (
    APP_VERSION,
    DEFAULT_CONFIG_DIR,
    DEFAULT_RESULTS_DIR,
    SCIPY_AVAILABLE,
    CalibrationResult,
    ModelConfig,
    OperatingConditions,
    OptimizationResult,
    SensitivityResult,
    build_technical_report,
    calibrate_kinetics,
    create_synthetic_calibration_dataset,
    default_config,
    ensure_default_config_files,
    evaluate_economics,
    load_config,
    run_grid_optimization,
    run_sensitivity_and_uncertainty,
    save_case_package,
    save_config,
    severity_label,
    simulate_conservative_fcc,
    timestamped_folder,
)


class PlotFrame(ttk.Frame):
    """Reusable Matplotlib canvas embedded in Tkinter."""

    def __init__(self, master: tk.Widget, figsize=(8, 4), dpi=100) -> None:
        super().__init__(master)
        self.figure = Figure(figsize=figsize, dpi=dpi)
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def draw(self) -> None:
        """Redraw the canvas with tight layout."""
        self.figure.tight_layout()
        self.canvas.draw_idle()


def safe_float(variable: tk.Variable, default: float) -> float:
    """Read a Tk variable as float, returning *default* on failure."""
    try:
        return float(variable.get())
    except Exception:
        return default


def open_folder(path: Path) -> None:
    """Open a folder using the operating system file manager."""
    path.mkdir(parents=True, exist_ok=True)
    try:
        if os.name == "nt":
            os.startfile(str(path.resolve()))  # type: ignore[attr-defined]
        elif os.name == "posix":
            os.system(f'xdg-open "{path.resolve()}" >/dev/null 2>&1 &')
    except Exception:
        messagebox.showinfo("Folder", str(path.resolve()))


class FCCZeoLabApp(tk.Tk):
    """Main Tkinter application for FCC-ZeoLab."""

    def __init__(self) -> None:
        super().__init__()
        self.title(APP_VERSION)
        self.geometry("1360x780")
        self.minsize(1100, 680)

        ensure_default_config_files(DEFAULT_CONFIG_DIR)
        self.config_model: ModelConfig = load_config(DEFAULT_CONFIG_DIR)
        self.current_conditions = OperatingConditions()
        self.current_simulation = None
        self.current_economics = None
        self.current_optimization: OptimizationResult | None = None
        self.current_calibration: CalibrationResult | None = None
        self.current_sensitivity: SensitivityResult | None = None
        self.current_report = ""
        self.calibration_data = pd.DataFrame()

        self.mode_var = tk.StringVar(value="Didactic")
        self.input_vars = {
            "zeolite_name": tk.StringVar(value="FAU/Y"),
            "riser_temperature_c": tk.DoubleVar(value=520.0),
            "residence_time_s": tk.DoubleVar(value=3.0),
            "catalyst_to_oil_ratio": tk.DoubleVar(value=6.0),
            "severity_index": tk.DoubleVar(value=0.55),
            "regenerated_catalyst_temperature_c": tk.DoubleVar(value=700.0),
            "regenerator_temperature_c": tk.DoubleVar(value=690.0),
            "oxygen_excess_fraction": tk.DoubleVar(value=0.15),
        }

        self._build_menu()
        self._build_toolbar()
        self._build_tabs()
        self._set_status("Ready.")
        self.run_current_case()

    # ------------------------------------------------------------------
    # GUI construction
    # ------------------------------------------------------------------

    def _build_menu(self) -> None:
        menu = tk.Menu(self)
        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="Open configuration folder", command=lambda: open_folder(DEFAULT_CONFIG_DIR))
        file_menu.add_command(label="Open results folder", command=lambda: open_folder(DEFAULT_RESULTS_DIR))
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.destroy)
        menu.add_cascade(label="File", menu=file_menu)

        run_menu = tk.Menu(menu, tearoff=False)
        run_menu.add_command(label="Run current case", command=self.run_current_case)
        run_menu.add_command(label="Optimize", command=self.run_optimization)
        run_menu.add_command(label="Generate report", command=self.generate_report)
        menu.add_cascade(label="Run", menu=run_menu)

        help_menu = tk.Menu(menu, tearoff=False)
        help_menu.add_command(label="About", command=self.show_about)
        menu.add_cascade(label="Help", menu=help_menu)
        self.config(menu=menu)

    def _build_toolbar(self) -> None:
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", padx=8, pady=6)
        ttk.Label(toolbar, text="Mode:", font=("Segoe UI", 9, "bold")).pack(side="left")
        ttk.Radiobutton(toolbar, text="Didactic", value="Didactic", variable=self.mode_var).pack(side="left", padx=4)
        ttk.Radiobutton(toolbar, text="Technical-scientific", value="Technical-scientific", variable=self.mode_var).pack(side="left", padx=4)
        ttk.Button(toolbar, text="Run current case", command=self.run_current_case).pack(side="right", padx=4)
        ttk.Button(toolbar, text="Optimize", command=self.run_optimization).pack(side="right", padx=4)
        ttk.Button(toolbar, text="Report", command=self.generate_report).pack(side="right", padx=4)
        self.status_label = ttk.Label(toolbar, text="", foreground="#444")
        self.status_label.pack(side="left", padx=20)

    def _build_tabs(self) -> None:
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True)
        self._build_home_tab()
        self._build_config_tab()
        self._build_case_tab()
        self._build_lumped_tab()
        self._build_energy_tab()
        self._build_regenerator_tab()
        self._build_constraints_tab()
        self._build_calibration_tab()
        self._build_sensitivity_tab()
        self._build_optimization_tab()
        self._build_report_tab()
        self._build_references_tab()

    def _build_home_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Home")
        text = tk.Text(tab, wrap="word", font=("Consolas", 10))
        text.pack(fill="both", expand=True, padx=8, pady=8)
        text.insert("1.0", f"""{APP_VERSION}
{'=' * len(APP_VERSION)}

This release implements the requested publication-oriented cleanup:

1. Complete English translation
   Menus, docstrings, internal identifiers, report sections, and generated text were rewritten in English.

2. Robust README.md
   The package includes a GitHub/Zenodo-ready README describing scope, limitations, installation, and usage.

3. Minimal urgent modularity
   fcc_core.py contains the scientific core.
   fcc_app.py contains the Tkinter interface.

4. requirements.txt
   Dependency versions are explicitly listed.

Important limitation
--------------------
The simulator is phenomenological and educational. It is not a refinery-grade FCC simulator.
Use it to teach trends, test software architecture, and explore calibrated toy models.
""")
        text.configure(state="disabled")

    def _build_config_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Configuration")
        left = ttk.Frame(tab)
        left.pack(side="left", fill="y", padx=8, pady=8)
        ttk.Button(left, text="Reload JSON configuration", command=self.reload_config).pack(fill="x", pady=4)
        ttk.Button(left, text="Save current configuration", command=self.save_current_config).pack(fill="x", pady=4)
        ttk.Button(left, text="Restore default configuration", command=self.restore_defaults).pack(fill="x", pady=4)
        ttk.Button(left, text="Open configuration folder", command=lambda: open_folder(DEFAULT_CONFIG_DIR)).pack(fill="x", pady=4)
        self.config_text = tk.Text(tab, wrap="none", font=("Consolas", 9))
        self.config_text.pack(side="right", fill="both", expand=True, padx=8, pady=8)
        self.update_config_view()

    def _build_case_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Case setup")
        panel = ttk.LabelFrame(tab, text="Operating conditions")
        panel.pack(side="left", fill="y", padx=8, pady=8)
        row = 0
        ttk.Label(panel, text="Zeolite").grid(row=row, column=0, sticky="w", padx=4, pady=3)
        ttk.Combobox(panel, textvariable=self.input_vars["zeolite_name"], values=list(self.config_model.zeolites.keys()), state="readonly", width=18).grid(row=row, column=1, sticky="w", padx=4, pady=3)
        row += 1
        for key, label, unit in [
            ("riser_temperature_c", "Riser temperature", "°C"),
            ("residence_time_s", "Residence time", "s"),
            ("catalyst_to_oil_ratio", "Catalyst/oil", "kg/kg"),
            ("severity_index", "Severity", "0–1"),
            ("regenerated_catalyst_temperature_c", "Regenerated catalyst", "°C"),
            ("regenerator_temperature_c", "Regenerator", "°C"),
            ("oxygen_excess_fraction", "Oxygen excess", "fraction"),
        ]:
            ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=3)
            ttk.Entry(panel, textvariable=self.input_vars[key], width=12).grid(row=row, column=1, sticky="w", padx=4, pady=3)
            ttk.Label(panel, text=unit).grid(row=row, column=2, sticky="w", padx=4, pady=3)
            row += 1
        ttk.Button(panel, text="Run current case", command=self.run_current_case).grid(row=row, column=0, columnspan=3, sticky="ew", padx=4, pady=8)
        self.case_text = tk.Text(tab, wrap="word", font=("Consolas", 10))
        self.case_text.pack(side="right", fill="both", expand=True, padx=8, pady=8)

    def _build_lumped_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Conservative lumped")
        self.lumped_plot = PlotFrame(tab, figsize=(9, 5))
        self.lumped_plot.pack(fill="both", expand=True, padx=8, pady=8)

    def _build_energy_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Riser energy")
        self.energy_plot = PlotFrame(tab, figsize=(9, 5))
        self.energy_plot.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        self.energy_text = tk.Text(tab, wrap="word", font=("Consolas", 10), width=48)
        self.energy_text.pack(side="right", fill="y", padx=8, pady=8)

    def _build_regenerator_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Riser-regenerator")
        self.regen_text = tk.Text(tab, wrap="word", font=("Consolas", 10))
        self.regen_text.pack(fill="both", expand=True, padx=8, pady=8)

    def _build_constraints_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Industrial constraints")
        self.constraints_text = tk.Text(tab, wrap="word", font=("Consolas", 10))
        self.constraints_text.pack(fill="both", expand=True, padx=8, pady=8)

    def _build_calibration_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Kinetic calibration")
        top = ttk.Frame(tab)
        top.pack(fill="x", padx=8, pady=8)
        ttk.Button(top, text="Generate synthetic data", command=self.generate_synthetic_data).pack(side="left", padx=4)
        ttk.Button(top, text="Load experimental CSV", command=self.load_calibration_csv).pack(side="left", padx=4)
        ttk.Button(top, text="Run calibration", command=self.run_calibration).pack(side="left", padx=4)
        ttk.Button(top, text="Apply fitted parameters", command=self.apply_calibrated_parameters).pack(side="left", padx=4)
        self.calibration_plot = PlotFrame(tab, figsize=(8, 4))
        self.calibration_plot.pack(side="right", fill="both", expand=True, padx=8, pady=8)
        self.calibration_text = tk.Text(tab, wrap="word", font=("Consolas", 9), width=58)
        self.calibration_text.pack(side="left", fill="both", expand=True, padx=8, pady=8)
        self.update_calibration_text()

    def _build_sensitivity_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Sensitivity and uncertainty")
        top = ttk.Frame(tab)
        top.pack(fill="x", padx=8, pady=8)
        ttk.Button(top, text="Run sensitivity and Monte Carlo", command=self.run_sensitivity).pack(side="left", padx=4)
        self.sensitivity_plot = PlotFrame(tab, figsize=(9, 4.5))
        self.sensitivity_plot.pack(side="right", fill="both", expand=True, padx=8, pady=8)
        self.sensitivity_text = tk.Text(tab, wrap="word", font=("Consolas", 9), width=58)
        self.sensitivity_text.pack(side="left", fill="both", expand=True, padx=8, pady=8)

    def _build_optimization_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Economic optimization")
        top = ttk.Frame(tab)
        top.pack(fill="x", padx=8, pady=8)
        ttk.Button(top, text="Run grid optimization", command=self.run_optimization).pack(side="left", padx=4)
        self.optimization_plot = PlotFrame(tab, figsize=(9, 4.2))
        self.optimization_plot.pack(fill="both", expand=True, padx=8, pady=8)
        columns = ["zeolite", "riser_temperature_c", "residence_time_s", "catalyst_to_oil_ratio", "severity_index", "profit_per_t_feed", "feasible", "status", "gasoline_pct", "coke_pct"]
        self.optimization_table = ttk.Treeview(tab, columns=columns, show="headings", height=9)
        for column in columns:
            self.optimization_table.heading(column, text=column)
            self.optimization_table.column(column, width=120, anchor="center")
        self.optimization_table.pack(fill="x", padx=8, pady=8)

    def _build_report_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="Technical report")
        top = ttk.Frame(tab)
        top.pack(fill="x", padx=8, pady=8)
        ttk.Button(top, text="Generate report", command=self.generate_report).pack(side="left", padx=4)
        ttk.Button(top, text="Save technical package", command=self.save_report_package).pack(side="left", padx=4)
        self.report_text = tk.Text(tab, wrap="word", font=("Consolas", 10))
        self.report_text.pack(fill="both", expand=True, padx=8, pady=8)

    def _build_references_tab(self) -> None:
        tab = ttk.Frame(self.notebook)
        self.notebook.add(tab, text="References")
        text = tk.Text(tab, wrap="word", font=("Segoe UI", 10))
        text.pack(fill="both", expand=True, padx=8, pady=8)
        text.insert("1.0", """Technical references and scope
================================

Core educational background:
- Sadeghbeigi, R. Fluid Catalytic Cracking Handbook.
- Speight, J. G. The Chemistry and Technology of Petroleum.
- Ancheyta, J. Modeling and Simulation of Catalytic Reactors for Petroleum Refining.
- Fogler, H. S. Elements of Chemical Reaction Engineering.
- Boudart, M.; Djéga-Mariadassou, G. Kinetics of Heterogeneous Catalytic Reactions.
- Corma, A. Inorganic solid acids and their use in acid-catalyzed hydrocarbon reactions.
- International Zeolite Association, Database of Zeolite Structures.

The present code implements phenomenological educational models inspired by these topics. It does not reproduce proprietary refinery correlations or vendor-specific catalyst models.
""")
        text.configure(state="disabled")

    # ------------------------------------------------------------------
    # Data flow and actions
    # ------------------------------------------------------------------

    def read_conditions(self) -> OperatingConditions:
        """Read operating conditions from the GUI."""
        return OperatingConditions(
            zeolite_name=self.input_vars["zeolite_name"].get(),
            riser_temperature_c=safe_float(self.input_vars["riser_temperature_c"], 520.0),
            residence_time_s=safe_float(self.input_vars["residence_time_s"], 3.0),
            catalyst_to_oil_ratio=safe_float(self.input_vars["catalyst_to_oil_ratio"], 6.0),
            severity_index=safe_float(self.input_vars["severity_index"], 0.55),
            regenerated_catalyst_temperature_c=safe_float(self.input_vars["regenerated_catalyst_temperature_c"], 700.0),
            regenerator_temperature_c=safe_float(self.input_vars["regenerator_temperature_c"], 690.0),
            catalyst_circulation_kg_per_kg_feed=safe_float(self.input_vars["catalyst_to_oil_ratio"], 6.0),
            oxygen_excess_fraction=safe_float(self.input_vars["oxygen_excess_fraction"], 0.15),
        )

    def run_current_case(self) -> None:
        """Run the case currently shown in the GUI."""
        try:
            self.current_conditions = self.read_conditions()
            self.current_simulation = simulate_conservative_fcc(self.config_model, self.current_conditions)
            self.current_economics = evaluate_economics(self.config_model, self.current_simulation, self.current_conditions)
            self.update_case_view()
            self.update_lumped_plot()
            self.update_energy_view()
            self.update_regenerator_view()
            self.update_constraints_view()
            self.generate_report(update_only=True)
            self._set_status("Current case completed.")
        except Exception as exc:
            self.show_error("Error while running current case", exc)

    def run_optimization(self) -> None:
        """Run grid optimization and update plots/table."""
        try:
            self.current_optimization = run_grid_optimization(self.config_model)
            self.update_optimization_view()
            self.generate_report(update_only=True)
            self._set_status("Grid optimization completed.")
        except Exception as exc:
            self.show_error("Error while running optimization", exc)

    def generate_synthetic_data(self) -> None:
        """Generate synthetic calibration data."""
        try:
            self.calibration_data = create_synthetic_calibration_dataset(self.config_model)
            self.update_calibration_text()
            self._set_status("Synthetic calibration dataset generated.")
        except Exception as exc:
            self.show_error("Error while generating synthetic data", exc)

    def load_calibration_csv(self) -> None:
        """Load calibration data from a CSV file."""
        path = filedialog.askopenfilename(title="Load calibration CSV", filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.calibration_data = pd.read_csv(path)
            self.update_calibration_text()
            self._set_status(f"Calibration CSV loaded: {path}")
        except Exception as exc:
            self.show_error("Error while loading calibration CSV", exc)

    def run_calibration(self) -> None:
        """Run kinetic calibration."""
        try:
            if self.calibration_data.empty:
                self.calibration_data = create_synthetic_calibration_dataset(self.config_model)
            self.current_calibration = calibrate_kinetics(self.config_model, self.calibration_data)
            self.update_calibration_text()
            self.update_calibration_plot()
            self.generate_report(update_only=True)
            self._set_status("Kinetic calibration completed.")
        except Exception as exc:
            self.show_error("Error while running kinetic calibration", exc)

    def apply_calibrated_parameters(self) -> None:
        """Apply fitted kinetic parameters to the active configuration."""
        if self.current_calibration is None:
            messagebox.showwarning("Calibration", "Run calibration first.")
            return
        self.config_model = dataclasses.replace(self.config_model, kinetics=self.current_calibration.fitted_parameters)
        self.run_current_case()
        self._set_status("Fitted kinetic parameters applied to active configuration.")

    def run_sensitivity(self) -> None:
        """Run sensitivity and uncertainty analysis."""
        try:
            self.current_conditions = self.read_conditions()
            self.current_sensitivity = run_sensitivity_and_uncertainty(self.config_model, self.current_conditions, samples=250)
            self.update_sensitivity_view()
            self.generate_report(update_only=True)
            self._set_status("Sensitivity and uncertainty analysis completed.")
        except Exception as exc:
            self.show_error("Error while running sensitivity analysis", exc)

    def generate_report(self, update_only: bool = False) -> None:
        """Generate and display the technical report."""
        if self.current_simulation is None or self.current_economics is None:
            self.run_current_case()
            return
        self.current_report = build_technical_report(
            self.config_model,
            self.current_conditions,
            self.current_simulation,
            self.current_economics,
            optimization=self.current_optimization,
            calibration=self.current_calibration,
            sensitivity=self.current_sensitivity,
        )
        self.report_text.delete("1.0", "end")
        self.report_text.insert("1.0", self.current_report)
        if not update_only:
            self.notebook.select(self.report_text.master)
            self._set_status("Technical report generated.")

    def save_report_package(self) -> None:
        """Save the current technical package to a timestamped folder."""
        try:
            if self.current_simulation is None or self.current_economics is None:
                self.run_current_case()
            folder = timestamped_folder("technical_package", DEFAULT_RESULTS_DIR)
            save_case_package(folder, self.config_model, self.current_conditions, self.current_simulation, self.current_economics, self.current_report)
            if self.current_optimization is not None:
                self.current_optimization.all_cases.to_csv(folder / "optimization_all_cases.csv", index=False, encoding="utf-8")
                self.current_optimization.feasible_cases.to_csv(folder / "optimization_feasible_cases.csv", index=False, encoding="utf-8")
            if self.current_calibration is not None:
                self.current_calibration.comparison.to_csv(folder / "calibration_comparison.csv", index=False, encoding="utf-8")
                self.current_calibration.parameter_table.to_csv(folder / "calibration_parameters.csv", index=False, encoding="utf-8")
            if self.current_sensitivity is not None:
                self.current_sensitivity.tornado.to_csv(folder / "sensitivity_tornado.csv", index=False, encoding="utf-8")
                self.current_sensitivity.monte_carlo.to_csv(folder / "monte_carlo.csv", index=False, encoding="utf-8")
            messagebox.showinfo("Saved", f"Technical package saved to:\n{folder.resolve()}")
            self._set_status(f"Saved technical package to {folder.resolve()}")
        except Exception as exc:
            self.show_error("Error while saving technical package", exc)

    # ------------------------------------------------------------------
    # View updates
    # ------------------------------------------------------------------

    def update_case_view(self) -> None:
        """Update text summary for the current case."""
        sim = self.current_simulation
        econ = self.current_economics
        lines = [APP_VERSION, "=" * len(APP_VERSION), ""]
        lines.append("Current case")
        lines.append("------------")
        for key, value in dataclasses.asdict(self.current_conditions).items():
            lines.append(f"{key}: {value}")
        lines.append(f"severity_label: {severity_label(self.current_conditions.severity_index)}")
        lines.append("")
        lines.append("Final yields")
        lines.append("------------")
        for key in ["conversion_pct", "residue_heavy_pct", "diesel_pct", "gasoline_pct", "lpg_pct", "dry_gas_pct", "coke_pct"]:
            lines.append(f"{key}: {sim.final[key]:.4f}")
        lines.append(f"mass_balance_error_pct: {sim.mass_balance_error_pct:.8f}")
        lines.append("")
        lines.append("Economic result")
        lines.append("---------------")
        lines.append(f"profit_per_t_feed: {econ.profit_per_t_feed:.4f}")
        lines.append(f"status: {econ.status}")
        lines.append(f"feasible: {econ.feasible}")
        self.case_text.delete("1.0", "end")
        self.case_text.insert("1.0", "\n".join(lines))

    def update_lumped_plot(self) -> None:
        """Update lumped mass plot."""
        history = self.current_simulation.history
        fig = self.lumped_plot.figure
        fig.clear()
        axis = fig.add_subplot(111)
        for column, label in [
            ("heavy_kg", "Heavy feed"),
            ("diesel_kg", "Diesel/LCO"),
            ("gasoline_kg", "Gasoline"),
            ("lpg_kg", "LPG"),
            ("dry_gas_kg", "Dry gas"),
            ("coke_kg", "Coke"),
        ]:
            axis.plot(history["time_s"], history[column], label=label, linewidth=2)
        axis.set_xlabel("Residence time (s)")
        axis.set_ylabel("Mass (kg per 100 kg feed)")
        axis.set_title("Conservative H/D/G/L/S/C lumped FCC model")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
        self.lumped_plot.draw()

    def update_energy_view(self) -> None:
        """Update riser energy plot and text."""
        summary = self.current_simulation.energy_summary
        fig = self.energy_plot.figure
        fig.clear()
        axis = fig.add_subplot(111)
        keys = ["sensible_heat_from_catalyst_kj", "feed_heating_kj", "vaporization_kj", "reaction_heat_kj", "heat_loss_kj", "net_heat_balance_kj"]
        values = [summary[key] for key in keys]
        axis.bar(range(len(keys)), values)
        axis.set_xticks(range(len(keys)))
        axis.set_xticklabels([key.replace("_kj", "").replace("_", "\n") for key in keys], rotation=0, fontsize=8)
        axis.set_ylabel("kJ per 100 kg feed")
        axis.set_title("Simplified riser energy balance")
        axis.grid(True, axis="y", alpha=0.3)
        self.energy_plot.draw()
        self.energy_text.delete("1.0", "end")
        self.energy_text.insert("1.0", "\n".join(f"{key}: {value:.4f}" for key, value in summary.items()))

    def update_regenerator_view(self) -> None:
        """Update regenerator summary."""
        summary = self.current_simulation.regenerator_summary
        self.regen_text.delete("1.0", "end")
        self.regen_text.insert("1.0", "\n".join(f"{key}: {value:.4f}" for key, value in summary.items()))

    def update_constraints_view(self) -> None:
        """Update industrial constraints diagnostics."""
        validation = self.current_simulation.validation
        lines = [
            f"status: {validation.status}",
            f"operational_score: {validation.operational_score:.2f}",
            "",
        ]
        if validation.issues:
            for issue in validation.issues:
                lines.append(f"{issue.severity}: {issue.field} = {issue.value}; {issue.message}")
        else:
            lines.append("No validation issues detected.")
        self.constraints_text.delete("1.0", "end")
        self.constraints_text.insert("1.0", "\n".join(lines))

    def update_optimization_view(self) -> None:
        """Update optimization table and plot."""
        result = self.current_optimization
        for item in self.optimization_table.get_children():
            self.optimization_table.delete(item)
        for _, row in result.all_cases.head(12).iterrows():
            self.optimization_table.insert("", "end", values=(
                row["zeolite"],
                f"{row['riser_temperature_c']:.0f}",
                f"{row['residence_time_s']:.1f}",
                f"{row['catalyst_to_oil_ratio']:.1f}",
                f"{row['severity_index']:.2f}",
                f"{row['profit_per_t_feed']:.2f}",
                row["feasible"],
                row["status"],
                f"{row['gasoline_pct']:.2f}",
                f"{row['coke_pct']:.2f}",
            ))
        fig = self.optimization_plot.figure
        fig.clear()
        axis = fig.add_subplot(111)
        top = result.all_cases.head(15)
        labels = [f"{r.zeolite}\n{int(r.riser_temperature_c)}C\ns={r.severity_index:.2f}" for r in top.itertuples()]
        axis.bar(range(len(top)), top["profit_per_t_feed"])
        axis.set_xticks(range(len(top)))
        axis.set_xticklabels(labels, rotation=80, fontsize=8)
        axis.set_ylabel("Profit ($/t feed)")
        axis.set_title("Top grid-optimization cases")
        axis.grid(True, axis="y", alpha=0.3)
        self.optimization_plot.draw()

    def update_calibration_text(self) -> None:
        """Update calibration text panel."""
        lines = [
            APP_VERSION,
            "=" * len(APP_VERSION),
            f"SciPy available: {SCIPY_AVAILABLE}",
            "",
        ]
        if self.calibration_data.empty:
            lines.append("No calibration dataset loaded. Use 'Generate synthetic data' or load a CSV with columns:")
            lines.append("zeolite,riser_temperature_c,residence_time_s,catalyst_to_oil_ratio,severity_index,heavy_kg,diesel_kg,gasoline_kg,lpg_kg,dry_gas_kg,coke_kg")
        else:
            lines.append(f"Calibration dataset rows: {len(self.calibration_data)}")
            lines.append(str(self.calibration_data.head(8)))
        if self.current_calibration is not None:
            lines.append("")
            lines.append(f"Optimizer used: {self.current_calibration.optimizer_used}")
            lines.append(f"Total RMSE: {self.current_calibration.rmse_total:.6f}")
            lines.append("")
            lines.append(str(self.current_calibration.parameter_table))
        self.calibration_text.delete("1.0", "end")
        self.calibration_text.insert("1.0", "\n".join(lines))

    def update_calibration_plot(self) -> None:
        """Update observed vs predicted calibration plot."""
        comparison = self.current_calibration.comparison
        fig = self.calibration_plot.figure
        fig.clear()
        axis = fig.add_subplot(111)
        columns = ["heavy_kg", "diesel_kg", "gasoline_kg", "lpg_kg", "dry_gas_kg", "coke_kg"]
        for column in columns:
            axis.scatter(comparison[f"observed_{column}"], comparison[f"predicted_{column}"], label=column, s=25)
        max_value = max(axis.get_xlim()[1], axis.get_ylim()[1])
        axis.plot([0, max_value], [0, max_value], linestyle="--", linewidth=1)
        axis.set_xlabel("Observed (kg per 100 kg feed)")
        axis.set_ylabel("Predicted (kg per 100 kg feed)")
        axis.set_title("Kinetic calibration: observed vs predicted")
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=7)
        self.calibration_plot.draw()

    def update_sensitivity_view(self) -> None:
        """Update sensitivity text and tornado plot."""
        result = self.current_sensitivity
        lines = ["Sensitivity and uncertainty summary", "===================================", ""]
        for key, value in result.summary.items():
            lines.append(f"{key}: {value}")
        self.sensitivity_text.delete("1.0", "end")
        self.sensitivity_text.insert("1.0", "\n".join(lines))
        fig = self.sensitivity_plot.figure
        fig.clear()
        axis = fig.add_subplot(111)
        tornado = result.tornado.sort_values("absolute_impact", ascending=True)
        axis.barh(tornado["parameter"], tornado["absolute_impact"])
        axis.set_xlabel("Absolute profit impact ($/t feed)")
        axis.set_title("Tornado sensitivity plot")
        axis.grid(True, axis="x", alpha=0.3)
        self.sensitivity_plot.draw()

    def update_config_view(self) -> None:
        """Display a configuration summary."""
        lines = [
            APP_VERSION,
            "Configuration loaded from JSON files.",
            f"Configuration folder: {DEFAULT_CONFIG_DIR.resolve()}",
            "",
            "Zeolites:",
        ]
        for name, zeolite in self.config_model.zeolites.items():
            lines.append(f"- {name}: pore={zeolite.pore_diameter_angstrom} Å, acidity={zeolite.acidity_index}, lpg_bias={zeolite.lpg_selectivity_bias}")
        lines.append("")
        lines.append("Feed:")
        for key, value in dataclasses.asdict(self.config_model.feed).items():
            lines.append(f"{key}: {value}")
        lines.append("")
        lines.append("Industrial bounds:")
        for key, value in dataclasses.asdict(self.config_model.bounds).items():
            lines.append(f"{key}: {value}")
        self.config_text.delete("1.0", "end")
        self.config_text.insert("1.0", "\n".join(lines))

    # ------------------------------------------------------------------
    # Configuration actions and diagnostics
    # ------------------------------------------------------------------

    def reload_config(self) -> None:
        """Reload configuration from JSON files."""
        try:
            self.config_model = load_config(DEFAULT_CONFIG_DIR)
            self.update_config_view()
            self.run_current_case()
            self._set_status("Configuration reloaded from JSON files.")
        except Exception as exc:
            self.show_error("Error while loading configuration", exc)

    def save_current_config(self) -> None:
        """Save active configuration to JSON files."""
        try:
            save_config(self.config_model, DEFAULT_CONFIG_DIR)
            self.update_config_view()
            self._set_status("Current configuration saved.")
        except Exception as exc:
            self.show_error("Error while saving configuration", exc)

    def restore_defaults(self) -> None:
        """Restore built-in default configuration."""
        if not messagebox.askyesno("Restore defaults", "Replace the active configuration with built-in defaults?"):
            return
        self.config_model = default_config()
        save_config(self.config_model, DEFAULT_CONFIG_DIR)
        self.update_config_view()
        self.run_current_case()
        self._set_status("Default configuration restored.")

    def _set_status(self, message: str) -> None:
        """Set status text."""
        self.status_label.configure(text=message)

    def show_about(self) -> None:
        """Show the about dialog."""
        messagebox.showinfo(
            "About FCC-ZeoLab",
            f"{APP_VERSION}\n\nScientific core: fcc_core.py\nInterface: fcc_app.py\n\nPhenomenological educational FCC simulator."
        )

    def show_error(self, title: str, exception: Exception) -> None:
        """Show a detailed exception dialog."""
        details = traceback.format_exc()
        messagebox.showerror(title, f"{exception}\n\nDetails:\n{details}")
        self._set_status(f"Error: {exception}")


def main() -> None:
    """Start the FCC-ZeoLab Tkinter application."""
    app = FCCZeoLabApp()
    app.mainloop()


if __name__ == "__main__":
    main()

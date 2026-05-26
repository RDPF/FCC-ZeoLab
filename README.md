# FCC-ZeoLab v3.0-rc4 — Modular English Edition

FCC-ZeoLab is a lightweight educational and research-prototyping simulator for **Fluid Catalytic Cracking (FCC)**, zeolite selectivity, riser-regenerator coupling, industrial constraints, kinetic calibration, sensitivity analysis, economic uncertainty, and automatic technical reporting.

This release was refactored for public sharing on GitHub and Zenodo. It separates the scientific core from the graphical interface and translates code documentation, internal identifiers, generated report text, and user-facing strings into English.

## What the simulator does

FCC-ZeoLab provides a compact environment to explore FCC trade-offs:

* conservative H/D/G/L/S/C lumped FCC model;
* simplified riser energy balance;
* simplified riser-regenerator coupling;
* coke, CO2, regenerated catalyst temperature, and activity diagnostics;
* industrial-like validation bounds;
* didactic economic evaluation;
* grid-based economic optimization;
* kinetic calibration from synthetic or experimental CSV data;
* local tornado sensitivity;
* Monte Carlo economic uncertainty;
* reproducible TXT/HTML technical reports;
* external JSON configuration files.

The lumped model uses the following lumps:

|Lump|Meaning|
|-|-|
|H|heavy feed / unconverted residue|
|D|diesel / LCO range material|
|G|gasoline range material|
|L|LPG / light hydrocarbons|
|S|dry gas|
|C|coke|

## Important limitations

FCC-ZeoLab is a **phenomenological educational simulator**. It is not a refinery-grade FCC model.

It does **not** replace:

* pilot plant data;
* MAT/ACE kinetic testing;
* proprietary refinery models;
* vendor-specific catalyst correlations;
* full riser hydrodynamics;
* CFD;
* detailed feed assays;
* rigorous regenerator gas/solid phase modeling;
* refinery LP planning tools;
* commercial FCC simulators.

Use it for teaching, preliminary reasoning, software architecture, and calibrated toy studies. Any industrial use would require rigorous calibration and validation against trusted refinery or pilot-plant data.

## Package structure

```text
fcc\\\_zeolab\\\_v3\\\_rc4\\\_modular\\\_english/
├── fcc\\\_core.py       # scientific core: physics, kinetics, validation, economics, calibration, reports
├── fcc\\\_app.py        # Tkinter graphical interface only
├── README.md         # this file
└── requirements.txt  # Python dependencies
```

The separation is intentional:

* import `fcc\\\_core.py` in Jupyter, tests, or scripts;
* run `fcc\\\_app.py` for the desktop GUI.

## Installation

Create and activate a clean Python environment. Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\\\\Scripts\\\\activate
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the graphical application

```bash
python fcc\\\_app.py
```

The application creates configuration files automatically in:

```text
fcc\\\_zeolab\\\_v3\\\_configs/
```

Results and reports are saved in:

```text
fcc\\\_zeolab\\\_v3\\\_results/
```

## Running the scientific core without the GUI

```bash
python fcc\\\_core.py
```

Or import it from a Python script or notebook:

```python
from fcc\\\_core import load\\\_config, OperatingConditions, simulate\\\_conservative\\\_fcc, evaluate\\\_economics

config = load\\\_config()
conditions = OperatingConditions(
    zeolite\\\_name="FAU/Y",
    riser\\\_temperature\\\_c=520.0,
    residence\\\_time\\\_s=3.0,
    catalyst\\\_to\\\_oil\\\_ratio=6.0,
    severity\\\_index=0.55,
)

simulation = simulate\\\_conservative\\\_fcc(config, conditions)
economics = evaluate\\\_economics(config, simulation, conditions)

print(simulation.final)
print(economics.profit\\\_per\\\_t\\\_feed)
```

## Calibration CSV format

The kinetic calibration module expects a CSV with these columns:

```text
zeolite,riser\\\_temperature\\\_c,residence\\\_time\\\_s,catalyst\\\_to\\\_oil\\\_ratio,severity\\\_index,heavy\\\_kg,diesel\\\_kg,gasoline\\\_kg,lpg\\\_kg,dry\\\_gas\\\_kg,coke\\\_kg
```

The GUI can also generate a synthetic calibration dataset for testing.

## Configuration files

The simulator creates editable JSON files:

```text
zeolites.json
feed.json
economics.json
constraints.json
kinetic\\\_params.json
riser\\\_energy.json
regenerator.json
metadata.json
```

These files allow users to modify zeolite descriptors, feed descriptors, economics, industrial bounds, kinetic constants, riser energy parameters, and regenerator parameters without editing the source code.

## Recommended workflow

1. Run `python fcc\\\_app.py`.
2. Review the configuration tab.
3. Run the default case.
4. Inspect conservative lumped yields, energy balance, regenerator diagnostics, and industrial constraints.
5. Run grid optimization.
6. Generate synthetic calibration data or load an experimental CSV.
7. Run calibration if needed.
8. Run sensitivity and uncertainty analysis.
9. Save the technical report package.

## Scientific caution

The numerical values supplied with this repository are **didactic defaults**. They are plausible enough to demonstrate engineering trends, but they are not fitted to a specific commercial unit, catalyst vendor, feedstock, or refinery operation.

Before using the code for research claims, calibrate against a transparent dataset and report uncertainty, residuals, and model limitations.

## Citation



Example:

```text
Dutra Pereira Filho, R. FCC-ZeoLab v3.0-rc4 — Modular English Edition. 2026
```

## License

This software is licensed under the BSD-3-Clause license.

## 

## Contact

Renato Dutra Pereira Filho - renatodutrapereira at gmail.com

in subject, please use: FCCZEOLAB




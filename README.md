[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25383412.svg)](https://doi.org/10.5281/zenodo.25383412)

# COSMO-SAC (2013)–Kikic–UFF

An open-source, license-free Python implementation of the **COSMO-SAC (2013)** segment activity coefficient thermodynamic model extended with **Kikic combinatorial volume scaling** ($V = A^{1.5}/6$) and **Universal Force Field (UFF)-derived dispersion parameters for iron ($\mathrm{Fe}$)**.

This codebase natively parses both commercial **SCM ADF binary Tape21 (`.t21`, KF format)** files and open-access **ORCA (`.orcacosmo`)** screening charge outputs without requiring proprietary Python bindings (`scm.plams`) or an active ADF license.

---

## Key Features

* **License-Free Dual-Format Parsers:**
  * `PurePythonKFReader`: Directly reads binary SCM ADF `.t21` (KF) archives from disk.
  * `parse_orcacosmo_2013`: Parses ORCA 6.x `%cosmors` `.orcacosmo` surface files and automatically converts coordinates and segment areas from Bohr to Ångström.
* **Full COSMO-SAC (2013) Engine:** Implements segment charge averaging, three-part $\sigma$-profile partitioning ($\mathrm{NHB}$, $\mathrm{OH}$, $\mathrm{OT}$), self-consistent segment activity coefficients ($\Gamma_m^t$), and one-fluid van der Waals dispersion for both `2013-ADF` and `2013-DMol3` parameterizations.
* **Organometallic & Transition-Metal Extensions:**
  * Replaces the standard Staverman–Guggenheim combinatorial term with Kikic surface-derived volume scaling ($V_{i,\mathrm{Kikic}} = A_i^{1.5}/6$) to eliminate size-asymmetry bias for bulky sandwich complexes.
  * Incorporates UFF-derived iron dispersion parameters ($\varepsilon_{\mathrm{Fe}}/k_{\mathrm{B}} = 8840\text{ K}$ in `2013-ADF`; $5800\text{ K}$ in `2013-DMol3`) and metal-excluded $\mathrm{sp}^2$ carbon hybridization detection for $\eta^5$-cyclopentadienyl rings.
* **Solid–Liquid Equilibrium (SLE) Solver:** Self-consistently solves saturation mole fractions ($x_{\mathrm{sat}}$) and molar solubilities ($C_{\mathrm{sat}}$, in $\mathrm{mol\,L^{-1}}$) across single conformers or multi-frame molecular dynamics trajectories.

---

## Installation & Dependencies

The core thermodynamic engine requires only **Python 3.8+** and **NumPy**:

```bash
pip install numpy
```

Optional packages for $\sigma$-profile plotting, statistical analysis, and 3D COSMO surface visualization:

```bash
pip install matplotlib scipy plotly
```

---

## Repository Contents

* `cosmosac_2013_kikic_uff_adf_orca_batch.py` — Main COSMO-SAC (2013)–Kikic–UFF engine and batch trajectory driver (`run_batch_cosmosac`).
* `cosmosac_2013_adf_orca_batch.py` — Baseline COSMO-SAC (2013) engine (Xiong et al., 2014) with Staverman–Guggenheim combinatorial term and separate-ion ionic liquid support.
* `run_single_pair.py` — Command-line driver for evaluating individual solute–solvent pairs (`.t21` or `.orcacosmo`).
* `plot_orca_cosmosurface.py` — Extracts total and exposed Fe COSMO cavity surface areas and exports interactive HTML and static `.eps`/`.png` 3D $\sigma$-surfaces.
* `droplet_diffusion_full_corrected.py` — Computes mass-weighted Kabsch-aligned Einstein MSD and Green–Kubo VACF self-diffusion coefficients for confined nanodroplets.
* `examples/` — Sample `.orcacosmo` inputs and the 42-conformer ferrocene–acetonitrile benchmark dataset.

---

## Quick Start

### 1. Trajectory-Averaged Solubility (Reproducing Manuscript Table 1)

Place your solute (`cosmors_frame_*.solute.orcacosmo`) and solvent (`cosmors_frame_*.solvent.orcacosmo`) files in the working directory and run:

```bash
python cosmosac_2013_kikic_uff_adf_orca_batch.py
```

By default, `cosmosac_2013_kikic_uff_adf_orca_batch.py` evaluates ferrocene in acetonitrile at $T = 297.0\text{ K}$ using `V_molar_solute = 135.33` $\mathrm{cm^3\,mol^{-1}}$, `V_molar_solvent = 52.86` $\mathrm{cm^3\,mol^{-1}}$, $T_m = 446.0\text{ K}$, and $\Delta H_{\mathrm{fus}} = 4.25\text{ kcal\,mol}^{-1}$, yielding:
* **Trajectory-Averaged SLE Solubility:** $C_{\mathrm{sat}} = 0.143 \pm 0.014\text{ mol\,L}^{-1}$ (Exp: $0.14\text{--}0.16\text{ mol\,L}^{-1}$)
* **Total Activity Coefficient:** $\ln \gamma_1^{\mathrm{tot}} = 2.545 \pm 0.087$ ($\mu^{\mathrm{ex}} = 1.502 \pm 0.052\text{ kcal\,mol}^{-1}$)

### 2. Single Solute–Solvent Pair Evaluation

Run `run_single_pair.py` (placed in the same directory as `cosmosac_2013_kikic_uff_adf_orca_batch.py` and `cosmosac_2013_adf_orca_batch.py`) with any `.t21` or `.orcacosmo` pair:

```bash
python run_single_pair.py solute.orcacosmo solvent.orcacosmo kikic-uff
python run_single_pair.py solute.t21 solvent.t21 original-2013
```

To customize temperature, composition (`x1`), physical molar volumes, or solid–liquid equilibrium (SLE) fusion parameters, call `run_single_pair_cosmosac()` directly in Python:

```python
from run_single_pair import run_single_pair_cosmosac

# Example 1: Solid organometallic solute (Kikic-UFF SLE solubility + activity coefficients)
run_single_pair_cosmosac(
    solute_file="cosmors_frame_0.solute.orcacosmo",
    solvent_file="cosmors_frame_0.solvent.orcacosmo",
    method="kikic-uff",
    param_set="2013-ADF",
    T=297.0,
    x1=0.0,
    V_molar_solute=135.33,   # Set to None to use raw COSMO cavity volume
    V_molar_solvent=52.86,   # Set to None to use raw COSMO cavity volume
    Tm_solute=446.0,         # Melting temperature (K)
    dH_fus_kcal=4.25,        # Enthalpy of fusion (kcal/mol)
    save_sigma_profiles=True,
    output_csv="single_pair_cosmo_result.csv",
)

# Example 2: Liquid mixture benchmark (Original 2013 activity coefficients, no SLE)
run_single_pair_cosmosac(
    solute_file="solute.t21",
    solvent_file="solvent.t21",
    method="original-2013",
    param_set="2013-ADF",
    T=298.15,
    x1=0.0,
    V_molar_solute=None,
    V_molar_solvent=None,
    Tm_solute=None,
    dH_fus_kcal=None,
)
```

### 3. 3D COSMO Surface Visualization & Exposed-Metal Area Analysis

Use `plot_orca_cosmosurface.py` to parse ORCA `.orcacosmo` screening surfaces, render interactive 3D $\sigma$-profiles and static publication-grade figures (reproducing Supporting Information Figures S2 and S4), and compute total versus exposed iron ($\mathrm{Fe}$) COSMO cavity surface areas:

* **Single-Conformer 3D Rendering (Interactive HTML + 600 DPI `.eps` / 300 DPI `.png`):**
  ```bash
  python plot_orca_cosmosurface.py cosmors_frame_1700.solute.orcacosmo
  ```
* **Ensemble Cavity Area Extraction & Correlation Analysis (`--all` mode):**
  ```bash
  python plot_orca_cosmosurface.py --all
  ```
  Across all `*.solute.orcacosmo` frames in the working directory, `--all` mode computes the mean total COSMO surface area ($187.92 \pm 1.85\,\mathrm{\AA}^2$) and exposed $\mathrm{Fe}$ cavity surface area ($0.62\text{--}13.31\,\mathrm{\AA}^2$), merges them with VDD and COSMO-SAC activity coefficient tables (`merged_42frames_cavity_vdd_cosmosac.csv`), and outputs Pearson correlation statistics.

### 4. Confined Nanodroplet Self-Diffusion & Transport Analysis

Use `droplet_diffusion_full_corrected.py` to extract translational self-diffusion coefficients ($D_{\mathrm{MSD}}$ and $D_{\mathrm{VACF}}$) for a solute inside a finite, non-periodic nanodroplet xTB-MD trajectory (reproducing Supporting Information Section S4 and Figure S9):

```bash
python droplet_diffusion_full_corrected.py
```

The script automatically:
1. **Removes Global Rigid-Body Drift:** Performs mass-weighted Kabsch singular value decomposition (SVD) alignment onto the solvent bath at every trajectory frame to eliminate whole-droplet translation and rotation.
2. **Applies Finite-Bath Recoil Scaling:** Evaluates solute–solvent relative center-of-mass displacements scaled by the reduced-mass factor $\mu_{\mathrm{fac}} = M_{\mathcal{B}} / (M_{\mathcal{S}} + M_{\mathcal{B}})$ to recover the exact tracer self-diffusion limit.
3. **Computes Dual Transport Estimators:** Evaluates 7-block Einstein Mean-Squared Displacement linear regressions ($D_{\mathrm{MSD}} = (8.95 \pm 1.39) \times 10^{-10}\,\mathrm{m^2\,s^{-1}}$) and integrates the Green–Kubo Velocity Autocorrelation Function up to its first zero crossing ($D_{\mathrm{VACF}} = 1.41 \times 10^{-9}\,\mathrm{m^2\,s^{-1}}$).

## Citation

If you use this software in your research, please cite:

1. **This Work:** Karmakar, A. Open-Source COSMO-SAC (2013) Implementation with Kikic Combinatorial and UFF Transition-Metal Dispersion Terms: Trajectory-Averaged Solubility and Solvation Thermodynamics of Ferrocene in Acetonitrile. *J. Chem. Inf. Model.* **2026**, *XX*, XXXX–XXXX.
2. **COSMO-SAC (2013):** Xiong, R.; Sandler, S. I.; Burnett, R. I. An Improvement to COSMO-SAC for Predicting Thermodynamic Properties. *Ind. Eng. Chem. Res.* **2014**, *53*, 8265–8278.
3. **Kikic Combinatorial Term:** Kikic, I.; Alessi, P.; Rasmussen, P.; Fredenslund, A. On the Combinatorial Part of the UNIFAC and UNIQUAC Models. *Can. J. Chem. Eng.* **1980**, *58*, 253–258.
4. **Universal Force Field (UFF):** Rappé, A. K.; Casewit, C. J.; Colwell, K. S.; Goddard, W. A., III; Skiff, W. M. UFF, a Full Periodic Table Force Field for Molecular Mechanics and Molecular Dynamics Simulations. *J. Am. Chem. Soc.* **1992**, *114*, 10024–10035.

---

## Acknowledgments

Foundational work was supported by the Laboratory Directed Research and Development (LDRD) program (Grant No. `20170046DR`) at Los Alamos National Laboratory (LANL), operated by Triad National Security, LLC, for the U.S. Department of Energy under Contract No. `89233218CNA000001`.

---

## License

This project is released under the **MIT License** — see the [LICENSE](LICENSE) file for details.


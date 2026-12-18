import csv
import os
import sys
import numpy as np

# Import Kikic-UFF engine (File 1) and Original COSMO-SAC 2013 engine (File 2)
from cosmosac_2013_kikic_uff_adf_orca_batch import (
    R_KCAL,
    cosmosac_2013_kikic_uff_binary,
    export_sigma_profiles,
    load_cosmo_file,
    solve_sle_solubility as solve_sle_kikic_uff,
)
from cosmosac_2013_adf_orca_batch import (
    cosmosac_2013_adf_binary,
    solve_sle_solubility as solve_sle_original_2013,
)

# ==============================================================================
# UNIFIED SINGLE SOLUTE-SOLVENT PAIR EXECUTION DRIVER
# ==============================================================================
def run_single_pair_cosmosac(
    solute_file,
    solvent_file,
    method="kikic-uff",            # Options: "kikic-uff" or "original-2013"
    param_set="2013-ADF",          # Options: "2013-ADF" or "2013-DMol3"
    T=297.0,
    x1=0.0,
    V_molar_solute=None,
    V_molar_solvent=None,
    Tb_solute=None,
    Tb_solvent=None,
    Tm_solute=None,
    dH_fus_kcal=None,
    dCp_cal=0.0,
    save_sigma_profiles=False,
    output_csv=None,
):
    """
    Evaluates COSMO-SAC activity coefficients, excess chemical potential, and
    optional SLE solubility for a single solute-solvent pair (.orcacosmo or .t21)
    using either:
      - method="kikic-uff"     : COSMO-SAC (2013)-Kikic+UFF formulation
      - method="original-2013" : Original Xiong et al. (2014) COSMO-SAC (2013)
    """
    if not os.path.exists(solute_file):
        raise FileNotFoundError(f"Solute file not found: '{solute_file}'")
    if not os.path.exists(solvent_file):
        raise FileNotFoundError(f"Solvent file not found: '{solvent_file}'")

    method_key = method.lower().strip()
    if method_key not in ("kikic-uff", "original-2013"):
        raise ValueError("Invalid method. Choose 'kikic-uff' or 'original-2013'.")

    c1 = load_cosmo_file(solute_file, param_set=param_set)
    c2 = load_cosmo_file(solvent_file, param_set=param_set)

    if save_sigma_profiles:
        sol_prefix = os.path.splitext(os.path.basename(solute_file))[0]
        solv_prefix = os.path.splitext(os.path.basename(solvent_file))[0]
        export_sigma_profiles(c1, prefix=sol_prefix, save_csv=True, save_plot=True)
        export_sigma_profiles(c2, prefix=solv_prefix, save_csv=True, save_plot=True)

    # Select binary activity coefficient & SLE solver based on chosen formulation
    if method_key == "kikic-uff":
        model_label = f"COSMO-SAC (2013)-Kikic+UFF ({param_set})"
        binary_fn = cosmosac_2013_kikic_uff_binary
        sle_fn = solve_sle_kikic_uff
    else:
        model_label = f"Original COSMO-SAC (2013) ({param_set})"
        binary_fn = cosmosac_2013_adf_binary
        sle_fn = solve_sle_original_2013

    ln_res, ln_comb, ln_dsp, ln_tot, V1_used, V2_used = binary_fn(
        c1,
        c2,
        x1=x1,
        T=T,
        V1_cm3=V_molar_solute,
        V2_cm3=V_molar_solvent,
        Tb1=Tb_solute,
        Tb2=Tb_solvent,
        param_set=param_set,
    )
    gamma_1 = float(np.exp(ln_tot))
    mu_ex_kcal = float(R_KCAL * T * ln_tot)

    if Tm_solute is not None and dH_fus_kcal is not None:
        x_sat, ln_gam_sat, gam_sat, conc_M = sle_fn(
            c1,
            c2,
            T=T,
            Tm=Tm_solute,
            dH_fus_kcal=dH_fus_kcal,
            dCp_cal=dCp_cal,
            V1_cm3=V_molar_solute,
            V2_cm3=V_molar_solvent,
            Tb1=Tb_solute,
            Tb2=Tb_solvent,
            param_set=param_set,
        )
    else:
        x_sat, ln_gam_sat, gam_sat, conc_M = np.nan, np.nan, np.nan, np.nan

    print("\n" + "=" * 70)
    print(f" {model_label} — SINGLE-PAIR SUMMARY")
    print("=" * 70)
    print(f"  Solute File           : {os.path.basename(solute_file)}")
    print(f"  Solvent File          : {os.path.basename(solvent_file)}")
    print(f"  Temperature (T)       : {T:.2f} K")
    print(f"  Solute Mole Frac (x1) : {x1:.6f}")
    print("-" * 70)
    print(f"  Solute COSMO Vol (V1) : {c1['vol_ang3']:.2f} A^3  | Area (A1): {c1['area']:.2f} A^2")
    print(f"  Solvent COSMO Vol (V2): {c2['vol_ang3']:.2f} A^3  | Area (A2): {c2['area']:.2f} A^2")
    print(f"  Molar Volumes Used    : V1 = {V1_used:.2f} cm^3/mol, V2 = {V2_used:.2f} cm^3/mol")
    print("-" * 70)
    print(f"  ln(gamma_1) residual      : {ln_res:+.6f}")
    print(f"  ln(gamma_1) combinatorial : {ln_comb:+.6f}")
    print(f"  ln(gamma_1) dispersion    : {ln_dsp:+.6f}")
    print(f"  ln(gamma_1) TOTAL         : {ln_tot:+.6f}  (gamma_1 = {gamma_1:.6f})")
    print(f"  Excess Chem. Potential    : {mu_ex_kcal:+.6f} kcal/mol")
    if not np.isnan(x_sat):
        print("-" * 70)
        print(f"  SLE Sat. Mole Frac (x_sat): {x_sat:.6f}")
        print(f"  SLE Molar Solubility      : {conc_M:.6f} mol/L")
    print("=" * 70 + "\n")

    result = {
        "Solute_File": os.path.basename(solute_file),
        "Solvent_File": os.path.basename(solvent_file),
        "Formulation": method_key,
        "Param_Set": param_set,
        "T_K": T,
        "x1": x1,
        "V1_cosmo_A3": c1["vol_ang3"],
        "A1_cosmo_A2": c1["area"],
        "V2_cosmo_A3": c2["vol_ang3"],
        "A2_cosmo_A2": c2["area"],
        "ln_gamma_res": ln_res,
        "ln_gamma_comb": ln_comb,
        "ln_gamma_disp": ln_dsp,
        "ln_gamma_tot": ln_tot,
        "gamma_1": gamma_1,
        "mu_ex_kcal_mol": mu_ex_kcal,
        "x_solubility": x_sat,
        "molar_solubility_M": conc_M,
    }

    if output_csv:
        with open(output_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result.keys()))
            writer.writeheader()
            writer.writerow(result)
        print(f"Saved single-pair results to: '{output_csv}'")

    return result


if __name__ == "__main__":
    # Usage:
    #   python3.15 run_single_pair.py <solute_file> <solvent_file> [kikic-uff|original-2013]
    sol_arg = sys.argv[1] if len(sys.argv) > 1 else "cosmors_frame_0.solute.orcacosmo"
    solv_arg = sys.argv[2] if len(sys.argv) > 2 else "cosmors_frame_0.solvent.orcacosmo"
    method_arg = sys.argv[3] if len(sys.argv) > 3 else "kikic-uff"

    run_single_pair_cosmosac(
        solute_file=sol_arg,
        solvent_file=solv_arg,
        method=method_arg,         # "kikic-uff" or "original-2013"
        param_set="2013-ADF",      # "2013-ADF" or "2013-DMol3"
        T=297.0,
        x1=0.0,
        V_molar_solute=135.33,       # Set e.g. 135.33 for Kikic-UFF ferrocene
        V_molar_solvent=52.86,      # Set e.g. 52.86 for Kikic-UFF ACN
        Tm_solute=446.0,           # Set to None if only computing activity coefficients
        dH_fus_kcal=4.25,          # Set to None if only computing activity coefficients
        dCp_cal=0.0,
        save_sigma_profiles=True,
        output_csv=f"single_pair_{method_arg.replace('-', '_')}_result.csv",
    )


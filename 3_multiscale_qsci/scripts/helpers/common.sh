# Shared configuration for the multiscale QSCI stage (B3LYP structures).
# Sourced by 1_pyscf_interface/ and 2_embedding/ drivers.

TARGET_QUBITS=52
QM_CHARGE=-1; QM_SPIN=0
MM_CUTOFF_A=15.0
MM_MODE="surface"          # surface = MM within cutoff of ANY QM atom
BASIS="def2-svp"; MAX_CYCLE=300; MAX_MEMORY=16000; MU_VAL=1000000
XC_GLOBAL="B3LYP"; XC_ACTIVE="B3LYP"; MO_SOURCE="global"
PARTITION="sap,wolpy,genoa,ice"; CPUS=32; MEM="0"

# ── Active-space atom definitions (resnum:atomname, or gro:INDEX) ──
BASE_4="381:ND1 383:HG1 382:C 383:OG1"
OXYANION="382:O"
BASE_5="$BASE_4 $OXYANION"
AMIDE_N="383:N"
WATER_3="gro:168156 gro:168157 gro:168158"
TRANSFER="$AMIDE_N $WATER_3"
SET_8="$BASE_4 $TRANSFER"
SET_9="$BASE_5 $TRANSFER"
# Forced into the QM region for ALL geometries so the act/env partition is
# consistent (this water is QM for TH but not for R/T1).
FORCE_QM_GRO="168156 168157 168158"

# ── Structures: B3LYP/DZVP reoptimized geometries from 2_reaction_path ──
RP="${REPO_ROOT}/2_reaction_path"
B3="${RP}/2_qmmm_reoptimization/b3lyp_restrained"
declare -A GEOM_GRO=(
    [R_restr]="$B3/R_restr/reopt.gro"
    [R_free]="${RP}/2_qmmm_reoptimization/free_R/R_b3lyp/reopt.gro"
    [T1_restr]="$B3/T1_restr/reopt.gro"
    [TH_restr]="$B3/TH_restr/reopt.gro"
    [E_restr]="${RP}/1_qmmm_reaction_path_construction/4_step_3_scan/nc_2.8/pes.gro"
    [E_free]="${RP}/2_qmmm_reoptimization/free_E/E_nc28_b3lyp/reopt.gro"
)
STRUCT_LABEL="B3LYP/DZVP"

# Which active regions per geometry
declare -A GEOM_REGIONS=(
    [R_restr]="4atom 5atom 8atom 9atom 9atom_2p"
    [R_free]="4atom 5atom 8atom 9atom 9atom_2p"
    [T1_restr]="4atom 5atom 8atom 9atom 9atom_2p"
    [TH_restr]="8atom 9atom 9atom_2p"
    [E_restr]="8atom 9atom 9atom_2p"
    [E_free]="8atom 9atom 9atom_2p"
)
GEOM_ORDER="R_restr R_free T1_restr TH_restr E_restr E_free"

# Topology (from the MD stage)
MOL="${REPO_ROOT}/1_molecular_structure/geometry_selection_run"
TOP_FILE="$MOL/build/topol.top"
TOP_INCLUDE_1="$MOL/build"
TOP_INCLUDE_2="$MOL/build/toppar"

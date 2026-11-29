# Sourced by every O2 job script (and by you in an interactive shell): `source o2/env.sh`
# Edit the two paths below ONCE for your account. Everything else derives from them.

# Where MIMIC data lives on O2. Use scratch (fast, big) or a lab folder; never your public home dir.
# chmod 700 the parent folder: only credentialed DUA signers may read MIMIC files.
export GRACE_SCRATCH="${GRACE_SCRATCH:-/n/scratch/users/${USER:0:1}/${USER}/grace}"
export GRACE_DATASETS="${GRACE_DATASETS:-$GRACE_SCRATCH/datasets}"   # holds files/<project>/<ver>/... (wget -x -nH)
export GRACE_DERIVED="${GRACE_DERIVED:-$GRACE_SCRATCH/derived}"     # labels, features, model outputs (MIMIC-derived)

# Conda env created by o2/setup_env.sh
export GRACE_ENV="${GRACE_ENV:-grace}"

# Repo root = parent of this file's folder; jobs run `python -m ...` from here.
GRACE_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export GRACE_REPO
export PYTHONPATH="$GRACE_REPO${PYTHONPATH:+:$PYTHONPATH}"

# Hugging Face cache for EchoCLIP weights (download once from a login node; see o2/README.md)
export HF_HOME="${HF_HOME:-$GRACE_SCRATCH/hf_cache}"
export HF_HUB_DISABLE_TELEMETRY=1

# O2 provides conda through a module. If `module load miniconda3` fails, run `module spider miniconda3`
# and put the exact version here (e.g. miniconda3/23.1.0).
if command -v module >/dev/null 2>&1; then
    module load miniconda3 >/dev/null 2>&1 || module load conda/miniforge3 >/dev/null 2>&1 || true
fi
if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$GRACE_ENV" 2>/dev/null || echo "[env.sh] conda env '$GRACE_ENV' not found: run o2/setup_env.sh"
fi

# Threads: use what SLURM gave us
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

umask 077   # new files (features, predictions) readable only by you
mkdir -p "$GRACE_DERIVED/models/logs"
cd "$GRACE_REPO" || return 1

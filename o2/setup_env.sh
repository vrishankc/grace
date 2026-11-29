#!/bin/bash
# One-time setup on O2. Run from a login node in the repo root:  bash o2/setup_env.sh
# Creates the conda env, installs the pipeline + echo dependencies, and pre-downloads EchoCLIP weights
# (compute nodes may not reach the internet).
set -eo pipefail   # no -u: conda activate scripts reference unset variables
source "$(dirname "$0")/env.sh"

if ! conda env list | grep -qE "^$GRACE_ENV\s"; then
    conda create -n "$GRACE_ENV" python=3.10 -y
fi
conda activate "$GRACE_ENV"

# Core pipeline (same pins as requirements.txt, except torch: use the CUDA build for O2's GPUs)
pip install "pandas==2.2.2" "numpy==1.26.4" "pyarrow>=14" "scikit-learn==1.5.1" "scipy==1.13.1" \
            "tabulate==0.9.0" "xgboost==2.1.4"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# Echo (EchoCLIP + DICOM decoding; MIMIC-IV-ECHO DICOMs may be JPEG-compressed)
pip install open_clip_torch "pydicom>=2.4" pylibjpeg pylibjpeg-libjpeg

mkdir -p "$GRACE_DATASETS" "$GRACE_DERIVED" "$HF_HOME"
chmod 700 "$GRACE_SCRATCH"

python - <<'EOF'
import open_clip
open_clip.create_model_and_transforms("hf-hub:mkaichristensen/echo-clip")
print("EchoCLIP weights cached")
EOF
python -c "import grace_models.train, xgboost, torch; print('imports ok; cuda available here:', torch.cuda.is_available())"
echo "Setup done. Next: download data (o2/README.md step 2), then  sbatch o2/run.sbatch labels"

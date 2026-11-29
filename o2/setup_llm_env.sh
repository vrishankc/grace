#!/bin/bash
# One-time setup of the MedGemma / Gemma 3 env on O2 (separate from "grace": needs a newer transformers).
# Run from a login node in the repo root:
#     bash o2/setup_llm_env.sh              # create env "grace-llm" and install packages (no model weights)
#     bash o2/setup_llm_env.sh --download   # also download the 4B weights into $HF_HOME (~8.6 GB each)
#     bash o2/setup_llm_env.sh --download --27b   # plus the 27B pair (~55 GB each; only with a big GPU)
# Before --download, with YOUR Hugging Face account:
#   1. accept the terms on huggingface.co/google/medgemma-4b-it (Health AI Developer Foundations terms)
#      and huggingface.co/google/gemma-3-4b-it (Gemma terms); same for the 27B repos if you use them
#   2. create a read token (huggingface.co/settings/tokens) and run:  conda activate grace-llm && hf auth login
#      (older huggingface_hub: huggingface-cli login). The token is stored under $HF_HOME, which is chmod 700.
# GPU jobs then run with --offline: compute nodes never touch the network and no MIMIC data leaves O2.
set -eo pipefail   # no -u: conda activate scripts reference unset variables
export GRACE_ENV=grace-llm
source "$(dirname "$0")/env.sh"

DOWNLOAD=0; BIG=0
for a in "$@"; do
    case "$a" in --download) DOWNLOAD=1 ;; --27b) BIG=1 ;; *) echo "unknown option $a"; exit 1 ;; esac
done

if ! conda env list | grep -qE "^$GRACE_ENV\s"; then
    conda create -n "$GRACE_ENV" python=3.11 -y
fi
conda activate "$GRACE_ENV"
pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-llm.txt
mkdir -p "$HF_HOME" && chmod 700 "$HF_HOME"
python -c "import transformers, torch, grace_models.llm.run; print('transformers', transformers.__version__, '| torch', torch.__version__, '| imports ok')"

if [ "$DOWNLOAD" = 1 ]; then
    REPOS="google/medgemma-4b-it google/gemma-3-4b-it"
    [ "$BIG" = 1 ] && REPOS="$REPOS google/medgemma-27b-text-it google/gemma-3-27b-it"
    python - $REPOS <<'EOF'
import sys
from huggingface_hub import snapshot_download
for repo in sys.argv[1:]:
    # weights + tokenizer + configs only
    path = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
    print("cached", repo, "->", path)
EOF
else
    echo "Weights NOT downloaded. When ready (terms accepted, logged in): bash o2/setup_llm_env.sh --download"
fi
echo "Next: o2/README.md section 7 (bash o2/llm_submit.sh)"

#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
ENV_PREFIX=${ENV_PREFIX:-"$ROOT/.venv"}
MAMBA_BIN=${MAMBA_BIN:-$(command -v mamba || command -v micromamba || true)}
PYTORCH_INDEX_URL=${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}

if [[ -z "$MAMBA_BIN" ]]; then
  echo "mamba or micromamba is required; set MAMBA_BIN explicitly" >&2
  exit 2
fi

"$MAMBA_BIN" create -y -p "$ENV_PREFIX" python=3.12 pip setuptools wheel
PYTHON_BIN="$ENV_PREFIX/bin/python"

"$PYTHON_BIN" -m pip install --upgrade pip
"$PYTHON_BIN" -m pip install --index-url "$PYTORCH_INDEX_URL" torch
"$PYTHON_BIN" -m pip install -e "$ROOT[folding]"

# This is the Biohub transformers revision used for the released feature path.
# Install it after ESM so its exact modeling_esmfold2 implementation wins.
"$PYTHON_BIN" -m pip install --no-deps --force-reinstall \
  "transformers @ git+https://github.com/Biohub/transformers.git@ef32577f55da19a4989cd7b22e004dc43a4998cb"

echo "Environment ready: $ENV_PREFIX"
echo "Activate with: source $ENV_PREFIX/bin/activate"

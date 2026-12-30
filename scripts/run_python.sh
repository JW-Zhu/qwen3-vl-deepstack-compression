#!/bin/bash
set -euo pipefail
ROOT="${VLM_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ROOT/.cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/.cache/matplotlib}"
export TMPDIR="${TMPDIR:-$ROOT/.cache/tmp}"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$ROOT/.cache/pycache}"
export MPLBACKEND=Agg
mkdir -p "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$TMPDIR" "$PYTHONPYCACHEPREFIX"
exec "${PYTHON:-python}" "$@"

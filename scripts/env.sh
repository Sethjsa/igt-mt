# scripts/env.sh — sourced by every SLURM job script in this repo.
#
# Activates the Python environment and sets cache locations. Jobs run from the
# repository root (submit the scripts from there), so relative paths resolve.
# Edit the defaults below, or export the variables before submitting AND make
# sure your cluster propagates them into jobs.

VENV="${IGT_MT_VENV:-.venv}"
if [[ -f "$VENV/bin/activate" ]]; then
    # shellcheck disable=SC1090,SC1091
    source "$VENV/bin/activate"
else
    echo "[env] WARNING: no virtualenv at '$VENV' — using $(command -v python)" >&2
fi

# HuggingFace cache (models are large; point this at scratch storage).
# export HF_HOME=/path/to/hf-cache

# Gated models (Llama, Gemma, EuroLLM): put your token in ./token, or export HF_TOKEN.
if [[ -z "${HF_TOKEN:-}" && -f token ]]; then
    export HF_TOKEN="$(tr -d '[:space:]' < token)"
fi

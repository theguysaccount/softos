#!/usr/bin/env sh
# SoftOS (Morel runtime) one-command installer for hardware you already own
# Supports: macOS Apple Silicon (native MLX Metal), Linux NVIDIA CUDA (4-bit QLoRA), CPU / WSL2
# Usage (recommended):          curl -fsSL https://softos.org/install.sh | sh
# Usage (from source checkout): ./install.sh
set -eu

DEFAULT_REPO_URL="https://github.com/theguysaccount/softos.git"

printf '\n==> SoftOS — The Personal AI OS (powered by the open-source Morel runtime)\n'
printf '    Owned compounding neural weights + local silicon pooling on hardware you already own\n\n'

# Resolve source directory (current checkout, SOFTOS_SRC / MOREL_SRC, or auto-clone public repo)
ROOT_DIR=""
if [ -f "./pyproject.toml" ] && [ -d "./morel" ]; then
  ROOT_DIR="$(pwd)"
elif [ -n "${SOFTOS_SRC:-}" ] && [ -f "${SOFTOS_SRC}/pyproject.toml" ]; then
  ROOT_DIR="${SOFTOS_SRC}"
elif [ -n "${MOREL_SRC:-}" ] && [ -f "${MOREL_SRC}/pyproject.toml" ]; then
  ROOT_DIR="${MOREL_SRC}"
else
  REPO_URL="${SOFTOS_REPO_URL:-${MOREL_REPO_URL:-$DEFAULT_REPO_URL}}"
  TARGET_DIR="${SOFTOS_HOME:-${MOREL_HOME:-$HOME/.softos/src}}"
  if ! command -v git >/dev/null 2>&1; then
    printf '==> ERROR: git is required to clone %s. Please install git and re-run.\n' "$REPO_URL" >&2
    exit 1
  fi
  printf '==> Syncing SoftOS runtime from %s into %s\n' "$REPO_URL" "$TARGET_DIR"
  mkdir -p "$(dirname "$TARGET_DIR")"
  if [ -d "$TARGET_DIR/.git" ]; then
    git -C "$TARGET_DIR" pull --ff-only
  else
    git clone --depth 1 "$REPO_URL" "$TARGET_DIR"
  fi
  ROOT_DIR="$TARGET_DIR"
fi

# Ensure uv is installed
if ! command -v uv >/dev/null 2>&1; then
  printf '==> Installing uv (Python runtime & package manager)...\n'
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

OS="$(uname -s)"
ARCH="$(uname -m)"

if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then
  BACKEND_LABEL="Apple Silicon ($ARCH) — native MLX Metal inference & overnight LoRA consolidation"
  EXTRA=".[mlx]"
elif command -v nvidia-smi >/dev/null 2>&1; then
  BACKEND_LABEL="NVIDIA CUDA GPU — PyTorch + PEFT 4-bit QLoRA consolidation"
  EXTRA=".[cuda]"
else
  BACKEND_LABEL="Generic CPU / AMD / WSL2 — core SoftOS daemon, MCP server & P2P Flashdrive"
  EXTRA="."
fi

printf '==> Hardware profile: %s\n' "$BACKEND_LABEL"

cd "$ROOT_DIR"
printf '==> Creating isolated Python 3.12 environment in %s/.venv\n' "$ROOT_DIR"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e "$EXTRA"

if [ -d "$ROOT_DIR/web" ] && { [ ! -d "$ROOT_DIR/web/dist" ] || [ "${MOREL_REBUILD_WEB:-0}" = "1" ]; }; then
  if command -v bun >/dev/null 2>&1; then
    (cd "$ROOT_DIR/web" && bun install && bun run build)
  elif command -v npm >/dev/null 2>&1; then
    (cd "$ROOT_DIR/web" && npm install && npm run build)
  fi
fi

mkdir -p "$HOME/.local/bin"
ln -sf "$ROOT_DIR/.venv/bin/softos" "$HOME/.local/bin/softos"
ln -sf "$ROOT_DIR/.venv/bin/morel" "$HOME/.local/bin/morel"

printf '\n==> SoftOS installed (CLI: softos, alias: morel)\n'
printf '    Make sure %s/.local/bin is on your PATH.\n\n' "$HOME"
printf '    softos doctor           Inspect hardware, RAM tier & cached local models\n'
printf '    softos up --lan         Launch 24/7 daemon + 6-tab UI (http://127.0.0.1:7474) + /v1 API\n'
printf '    softos mcp serve        Expose 12 local tools to Claude Code, Cursor & Codex via stdio MCP\n'
printf '    softos pod pair --serve Pair a second laptop over Wi-Fi in 1 command (AES-256-GCM P2P)\n'
printf '    softos shard            Pool this machine as a Ring 1 layer-sharded node\n'
printf '    softos shield redact    Compile Ring 2 prompts locally in 0.11 ms\n'
printf '    softos dream            Run overnight KL Distillation + Contrastive ORPO\n'
printf '    softos backup brain.zip Export portable brain archive to rebase onto newer open models\n\n'

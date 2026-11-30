#!/usr/bin/env bash
# Clone the official H-Net code and the kernel repos it depends on, at the commits
# hnet/pyproject.toml pins, into $1 (default: ./hnet_reference). Used by compare_hnet.py.
set -euo pipefail
DEST="${1:-hnet_reference}"
mkdir -p "$DEST" && cd "$DEST"

clone_at() {  # url dir rev
  [ -d "$2" ] || git clone -q "$1" "$2"
  git -C "$2" fetch -q --depth 1 origin "$3" 2>/dev/null || true
  git -C "$2" checkout -q "$3"
  echo "$2 @ $(git -C "$2" rev-parse --short HEAD)"
}

clone_at https://github.com/goombalab/hnet.git          hnet           3673fe1
clone_at https://github.com/state-spaces/mamba.git      mamba          a6a1dae6efbf804c9944a0c2282b437deb4886d8
clone_at https://github.com/Dao-AILab/flash-attention.git flash-attention v2.8.0.post2
clone_at https://github.com/Dao-AILab/causal-conv1d.git causal-conv1d  e940ead2fd962c56854455017541384909ca669f

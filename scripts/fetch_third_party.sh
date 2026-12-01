#!/usr/bin/env bash
# Clone the external code this project builds on, pinned to the commits it was developed against.
#   mamba.py      - pure-PyTorch selective SSM (Mamba) with parallel scan; base of the Physics-SSM (Stage III)
#   Pytorch-UNet  - U-Net building blocks; base of the compact segmentation net (Stage I)
#   sam2          - optional, needs torch>=2.5 and ideally a CUDA GPU (Stage I, promptable propagation)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party

clone () {  # url dir commit
  if [ ! -d "third_party/$2/.git" ]; then
    git clone --filter=blob:none "$1" "third_party/$2"
  fi
  git -C "third_party/$2" fetch --depth 1 origin "$3" 2>/dev/null || true
  git -C "third_party/$2" checkout -q "$3"
  echo "$2 @ $(git -C third_party/$2 rev-parse --short HEAD)"
}

clone https://github.com/alxndrTL/mamba.py        mamba.py      5c4136c2c28bc10d5d6655aa81b7a60051b50f00
clone https://github.com/milesial/Pytorch-UNet    Pytorch-UNet  21d7850f2af30a9695bbeea75f3136aa538cfc4a

if [ "${1:-}" = "--with-sam2" ]; then
  clone https://github.com/facebookresearch/sam2 sam2 main
  echo "Install with: pip install -e third_party/sam2 ; then download checkpoints (third_party/sam2/checkpoints/download_ckpts.sh)"
fi

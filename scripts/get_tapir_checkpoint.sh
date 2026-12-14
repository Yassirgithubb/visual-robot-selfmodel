#!/usr/bin/env bash
# Download the BootsTAPIR checkpoint (about 220 MB) into checkpoints/.
set -euo pipefail
mkdir -p "$(dirname "$0")/../checkpoints"
curl -fL -o "$(dirname "$0")/../checkpoints/bootstapir_checkpoint_v2.pt" \
  https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt

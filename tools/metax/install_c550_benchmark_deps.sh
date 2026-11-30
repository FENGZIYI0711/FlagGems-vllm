#!/usr/bin/env bash
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# Prepare the generic 0.32 benchmark image after exposing the MACA SDK.
set -euo pipefail

if [[ $# != 2 ]]; then
    echo "Usage: bash $0 <FlagGems checkout> <empty-wheel directory>" >&2
    exit 2
fi
gems=$(cd "$1" && pwd)
wheelhouse=$(cd "$2" && pwd)
repo=$(cd "$(dirname "$0")/../.." && pwd)
python=$(command -v python)

if ! compgen -G "$wheelhouse/vllm-0.32.0+empty-*.whl" >/dev/null; then
    echo "Expected the vllm 0.32.0+empty wheel in $wheelhouse" >&2
    exit 1
fi

# FlagGems selects MetaX Torch along with its dependencies.
(cd "$gems" && uv pip install --python "$python" -e '.[test,metax]')

# The benchmark extras preserve the active image runtime. Replace the CUDA
# media wheels and supply the compiler explicitly for this image only.
uv pip install --python "$python" --no-config --no-deps \
    --index-url https://repos.metax-tech.com/r/maca-pypi/simple \
    'triton==3.6.0+metax3.9.0.8' \
    'torchvision==0.25.0+metax3.9.0.8torch2.10' \
    'torchaudio==2.4.1+metax3.9.0.8torch2.10'

(cd "$repo" && uv pip install --python "$python" --find-links "$wheelhouse" -e '.[test,metax]')

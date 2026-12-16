#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Run inside the dedicated PanoDF environment: replace any previously installed backend.
python -m pip install --no-build-isolation --no-deps --force-reinstall "$ROOT/nerficg/src/Methods/SPaGS/SPaGSCudaBackend"

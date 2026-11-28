#!/usr/bin/env bash
# MARS — minimal install helper.
#
# Installs CPU reference dependencies by default and runs optional checks.
# Designed for Python 3.10+ on Linux/macOS.
#
# Usage:
#   bash scripts/install.sh
#   bash scripts/install.sh --smoke-test
#   bash scripts/install.sh --full --smoke-test

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
REQ_FILE="${ROOT}/requirements-cpu.txt"
SMOKE_TEST=false

for arg in "$@"; do
    case "${arg}" in
        --full) REQ_FILE="${ROOT}/requirements.txt" ;;
        --smoke-test) SMOKE_TEST=true ;;
        *)
            printf 'unknown argument: %s\n' "${arg}" >&2
            exit 2
            ;;
    esac
done

"${PYTHON_BIN}" -m pip install -r "${REQ_FILE}"
"${PYTHON_BIN}" -m pip install "${ROOT}"

if [[ "${SMOKE_TEST}" == true ]]; then
    "${PYTHON_BIN}" - <<'PY'
import importlib

from loguru import logger

mods = [
    "mars_routing.models",
    "mars_routing.defenses",
    "mars_routing.routing",
    "mars_routing.metrics",
    "mars_routing.pipeline",
    "mars_routing.attacks",
    "mars_routing.demo",
]
failed = []
for module in mods:
    try:
        importlib.import_module(module)
        logger.info("Imported {}", module)
    except Exception as exc:
        logger.error("Failed to import {}: {}", module, exc)
        failed.append(module)

if failed:
    raise SystemExit(1)
PY
fi

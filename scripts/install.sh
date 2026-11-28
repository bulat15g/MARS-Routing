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
        *) echo "unknown argument: ${arg}" >&2; exit 2 ;;
    esac
done

echo "[mars/install] installing requirements from ${REQ_FILE}"
"${PYTHON_BIN}" -m pip install -r "${REQ_FILE}"
"${PYTHON_BIN}" -m pip install "${ROOT}"

if [[ "${SMOKE_TEST}" == true ]]; then
    echo "[mars/install] running import smoke test"
    "${PYTHON_BIN}" - <<'PY'
import importlib

mods = [
    "software.mars.src.models",
    "software.mars.src.defenses",
    "software.mars.src.routing",
    "software.mars.src.metrics",
    "software.mars.src.pipeline",
    "software.mars.src.attacks",
]
failed = []
for m in mods:
    try:
        importlib.import_module(m)
        print(f"  OK  {m}")
    except Exception as exc:
        print(f"  FAIL {m}: {exc}")
        failed.append(m)

if failed:
    raise SystemExit(f"import smoke test failed: {', '.join(failed)}")
PY
fi

echo "[mars/install] done."

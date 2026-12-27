#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_EXE="${REPO_ROOT}/NBA2K27-Subtitles.exe"

python3 "${SCRIPT_DIR}/generate_icon.py"

x86_64-w64-mingw32-windres \
    -I "${SCRIPT_DIR}" \
    -i "${SCRIPT_DIR}/app.rc" \
    -o "${SCRIPT_DIR}/app_res.o" \
    -O coff

x86_64-w64-mingw32-g++ \
    -Os -s -Wall -Wextra \
    -mwindows -municode \
    -static-libgcc -static-libstdc++ \
    "${SCRIPT_DIR}/launcher.cpp" \
    "${SCRIPT_DIR}/app_res.o" \
    -o "${OUT_EXE}" \
    -luser32 -lkernel32

rm -f "${SCRIPT_DIR}/app_res.o"

ls -lh "${OUT_EXE}"
echo "--- PE Subsystem & Imports ---"
x86_64-w64-mingw32-objdump -p "${OUT_EXE}" | grep -E "Subsystem|DLL Name:"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
x86_64-w64-mingw32-g++ \
  -std=c++17 -O2 -s -Wall -Wextra \
  -shared -static -static-libgcc -static-libstdc++ \
  -Wl,--enable-stdcall-fixup \
  -o xaudio2_9redist.dll \
  xaudio2_bridge.cpp xaudio2_9redist.def
ls -lh xaudio2_9redist.dll
x86_64-w64-mingw32-objdump -p xaudio2_9redist.dll | grep -E "DLL Name:|\[[ ]*[0-9]+\] "

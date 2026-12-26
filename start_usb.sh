#!/usr/bin/env bash
set -euo pipefail

PORT="${1:-8765}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

find_adb() {
  if [[ -n "${ADB:-}" && -x "${ADB}" ]]; then
    echo "$ADB"
    return 0
  fi
  if command -v adb >/dev/null 2>&1; then
    command -v adb
    return 0
  fi
  for candidate in \
    "${ANDROID_HOME:-}/platform-tools/adb" \
    "${ANDROID_SDK_ROOT:-}/platform-tools/adb" \
    "${HOME:-}/Android/Sdk/platform-tools/adb" \
    "${HOME:-}/Library/Android/sdk/platform-tools/adb"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

if ADB_BIN="$(find_adb)"; then
  if "$ADB_BIN" get-state >/dev/null 2>&1; then
    "$ADB_BIN" reverse "tcp:${PORT}" "tcp:${PORT}"
    echo "[✓] USB adb reverse ready: phone 127.0.0.1:${PORT} -> PC :${PORT}"
  else
    echo "[i] No USB device attached yet; plug in phone with USB debugging enabled or use Wi-Fi discovery."
  fi
else
  echo "[i] adb not found in PATH or ANDROID_HOME; starting server for Wi-Fi mode."
fi

shift || true
exec python3 "${SCRIPT_DIR}/rayleighstack_server.py" --port "$PORT" "$@"

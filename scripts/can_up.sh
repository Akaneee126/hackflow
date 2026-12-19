#!/usr/bin/env bash
# Bring up can0..can3 at 1 Mbps classic CAN (RS05). Needs root: sudo scripts/can_up.sh [down]
# Close the Lingzu debug tool first: one owner per bus.
set -euo pipefail
ACTION="${1:-up}"
for i in 0 1 2 3; do
  if=can$i
  ip link show "$if" >/dev/null 2>&1 || { echo "$if: missing" >&2; continue; }
  ip link set "$if" down
  if [ "$ACTION" = up ]; then
    ip link set "$if" up type can bitrate 1000000
    echo "$if: up @1Mbps"
  else
    echo "$if: down"
  fi
done

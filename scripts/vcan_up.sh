#!/usr/bin/env bash
# Create vcan0..vcan3 so tests/test_socketcan.py VirtualTests run. Needs root.
set -euo pipefail
modprobe vcan
for i in 0 1 2 3; do
  ip link show vcan$i >/dev/null 2>&1 || ip link add dev vcan$i type vcan
  ip link set up vcan$i
done
echo "vcan0..vcan3 up"

#!/usr/bin/env bash
# Start the hackflow web service on Linux. .env is loaded by the app itself.
# The web process never opens motor buses (FakeArm only).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=.venv-linux/bin/python
[ -x "$PY" ] || PY=.venv/bin/python
[ -x "$PY" ] || { echo "no venv: create .venv-linux first" >&2; exit 1; }

# Hikrobot MVS SDK (only needed when camera = mvs:N)
if [ -d /opt/MVS/lib ]; then
  # SDK loader appends /64/libMvCameraControl.so itself; value must be /opt/MVS/lib, not .../lib/64
  export MVCAM_COMMON_RUNENV=/opt/MVS/lib
  export LD_LIBRARY_PATH="/opt/MVS/lib/64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# Offscreen rendering without a desktop session
if [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
  export MUJOCO_GL="${MUJOCO_GL:-egl}"
fi

exec "$PY" -m hackflow.app

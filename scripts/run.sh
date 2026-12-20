#!/usr/bin/env bash
set -euo pipefail
IMAGE="${IMAGE:-franka-sim2sim:20261214-jax092}"
GPU_DEVICE="${GPU_DEVICE:-0}"
SHM_SIZE="${SHM_SIZE:-16g}"
HOST_MOUNT="${HOST_MOUNT:-/data1/ly:/data1/ly}"

if [[ "$(docker context show)" != "rootless" ]]; then
  echo "ERROR: docker context is not rootless: $(docker context show)" >&2
  exit 1
fi

TTY_FLAGS=()
if [[ -t 0 && -t 1 ]]; then TTY_FLAGS=(-it); fi

if [[ $# -eq 0 ]]; then
  CMD="bash -l"
else
  CMD="$*"
fi

exec docker run --rm "${TTY_FLAGS[@]}" \
  --device "nvidia.com/gpu=${GPU_DEVICE}" \
  --shm-size "${SHM_SIZE}" \
  -v "${HOST_MOUNT}" \
  -w /data1/ly/franka-sim2sim \
  -e GPU_DEVICE="${GPU_DEVICE}" \
  "$IMAGE" bash -lc "$CMD"

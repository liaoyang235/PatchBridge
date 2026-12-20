#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="/data1/ly/franka-sim2sim"
IMAGE="${IMAGE:-franka-sim2sim:20261214-jax092}"

if [[ "$(docker context show)" != "rootless" ]]; then
  echo "ERROR: docker context is not rootless: $(docker context show)" >&2
  exit 1
fi

cd "$PROJECT_DIR"
df -h /data0 | tail -1
docker build -f docker/Dockerfile -t "$IMAGE" .
echo "Built $IMAGE"

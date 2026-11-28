#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Run SAM 3 + FRTPose-WAPR.v2 inside a Fritingo/robot-infra Selkies K8s Pod
# via `mig-podman` (Rootless Podman + RTX PRO 6000 +gfx MIG + CycloneDDS lo).
#
# Prerequisites inside robot-infra Pod:
#   1. Load air-gapped image once:  podman load -i sam3-wapr-pose-jazzy-cu128.tar
#   2. Copy pre-fetched cache to:   ~/6d-pose/cache/{wapr,huggingface,torch}
#   3. Start Isaac Sim 6.2:         ISAAC_ENABLE_ROS2_BRIDGE=1 launch-isaac-sim
#   4. Run this script:             ./deploy/robot-infra/run-in-mig-podman.sh
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

IMAGE="${POSE_IMAGE:-localhost/sam3-wapr-pose:jazzy-cu128}"
SAM3_BACKEND="${SAM3_BACKEND:-sam3}"
WAPR_BACKEND="${WAPR_BACKEND:-trt}"
OUTPUT_FRAME="${OUTPUT_FRAME:-world}"
OFFLINE_MODE="${AIRGAPPED_OFFLINE:-1}"
USE_SIM_TIME="${USE_SIM_TIME:-true}"
PUBLISH_DEBUG_IMAGE="${PUBLISH_DEBUG_IMAGE:-true}"

# Verify mig-podman is available (provided by Fritingo/robot-infra)
if ! command -v mig-podman >/dev/null 2>&1; then
  echo "[ERROR] 'mig-podman' not found. Run this script inside a Fritingo/robot-infra Pod," >&2
  echo "        or use 'docker compose' on standalone Ubuntu hosts." >&2
  exit 1
fi

mkdir -p "${REPO_ROOT}/cache/wapr" "${REPO_ROOT}/cache/huggingface" "${REPO_ROOT}/cache/torch"

EXTRA_ENV=()
if [[ "${OFFLINE_MODE}" == "1" ]]; then
  EXTRA_ENV+=(-e "HF_HUB_OFFLINE=1" -e "TRANSFORMERS_OFFLINE=1")
fi
if [[ -n "${HF_TOKEN:-}" ]]; then
  EXTRA_ENV+=(-e "HF_TOKEN=${HF_TOKEN}")
fi

echo "[6d-pose x robot-infra] Launching via mig-podman:"
echo "  IMAGE=${IMAGE}"
echo "  ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0} | RMW=${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
echo "  CYCLONEDDS_URI=${CYCLONEDDS_URI:-file:///etc/ros/cyclonedds.xml}"
echo "  SAM3=${SAM3_BACKEND} | WAPR=${WAPR_BACKEND} | OUTPUT_FRAME=${OUTPUT_FRAME} | OFFLINE=${OFFLINE_MODE}"

# mig-podman automatically injects:
#   --network=host --ipc=host --cgroups=disabled --security-opt label=disable
#   MIG /dev/nvidia* + /dev/nvidia-caps/* + libEGL_nvidia.so* + 10_nvidia.json
#   ROS_DOMAIN_ID + RMW_IMPLEMENTATION + CYCLONEDDS_URI (with :ro bind mount)
exec mig-podman run --rm -it \
  --name sam3-wapr-pose \
  -e "PYOPENGL_PLATFORM=egl" \
  -e "WAPR_BACKEND=${WAPR_BACKEND}" \
  -e "WAPR_CACHE_DIR=/workspace/cache/wapr" \
  -e "HF_HOME=/workspace/cache/huggingface" \
  -e "TORCH_HOME=/workspace/cache/torch" \
  "${EXTRA_ENV[@]}" \
  -v "${REPO_ROOT}/config:/workspace/config:ro" \
  -v "${REPO_ROOT}/assets:/workspace/assets:ro" \
  -v "${REPO_ROOT}/cache/wapr:/workspace/cache/wapr:rw" \
  -v "${REPO_ROOT}/cache/huggingface:/workspace/cache/huggingface:rw" \
  -v "${REPO_ROOT}/cache/torch:/workspace/cache/torch:rw" \
  "${IMAGE}" \
  ros2 launch sam3_wapr_pose isaac_sim.launch.py \
    use_sim_time:="${USE_SIM_TIME}" \
    sam3_backend:="${SAM3_BACKEND}" \
    wapr_backend:="${WAPR_BACKEND}" \
    output_frame:="${OUTPUT_FRAME}" \
    publish_debug_image:="${PUBLISH_DEBUG_IMAGE}" \
    "$@"

#!/usr/bin/env bash
set -e

# 1. Source ROS 2 Jazzy
if [ -f "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash" ]; then
  source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
fi

# 2. Activate Python 3.12 virtualenv (with --system-site-packages)
if [ -f "/opt/venv/bin/activate" ]; then
  source "/opt/venv/bin/activate"
fi

# 3. Source local colcon workspace overlay
if [ -f "/workspace/ros2_ws/install/setup.bash" ]; then
  source "/workspace/ros2_ws/install/setup.bash"
fi

# 4. Ensure venv site-packages precedes system packages while retaining ROS 2 PYTHONPATH
VENV_SITE=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])" 2>/dev/null || true)
if [ -n "${VENV_SITE}" ]; then
  export PYTHONPATH="${VENV_SITE}:${PYTHONPATH:-}"
fi

# 5. Configure CycloneDDS if config file exists
if [ -f "/etc/cyclonedds.xml" ] && [ -z "${CYCLONEDDS_URI:-}" ]; then
  export CYCLONEDDS_URI="file:///etc/cyclonedds.xml"
fi

exec "$@"

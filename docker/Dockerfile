# ==============================================================================
# SAM 3 + WAPR (FRTPose-WAPR.v2) + ROS 2 Jazzy Docker Image
# Target Hardware: Ubuntu 24.04 + NVIDIA RTX 5070 Ti (Blackwell sm_120, CUDA 12.8)
# ==============================================================================
ARG CUDA_IMAGE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

ARG INSTALL_UPSTREAM_MODELS=1
ARG ROS_DISTRO=jazzy
ARG PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu128

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=Asia/Taipei \
    LANG=en_US.UTF-8 \
    LC_ALL=en_US.UTF-8 \
    ROS_DISTRO=${ROS_DISTRO} \
    # Ada Lovelace (RTX 4070 Ti SUPER, sm_89) + Blackwell (RTX 5070 Ti, sm_120) native CUDA compilation
    TORCH_CUDA_ARCH_LIST="8.9;12.0" \
    CUDA_HOME=/usr/local/cuda \
    # Headless NVIDIA OpenGL / EGL offscreen rendering for WAPR batched mesh renderer
    NVIDIA_DRIVER_CAPABILITIES=all \
    PYOPENGL_PLATFORM=egl \
    __GLX_VENDOR_LIBRARY_NAME=nvidia \
    # Persistent caches (mounted via docker-compose volumes)
    WAPR_CACHE_DIR=/workspace/cache/wapr \
    HF_HOME=/workspace/cache/huggingface \
    TORCH_HOME=/workspace/cache/torch \
    # Virtualenv wired to system Python 3.12 (--system-site-packages) for zero ROS 2 rclpy ABI conflict
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/usr/local/cuda/bin:${PATH}"

# ------------------------------------------------------------------------------
# 1. Base OS tools, locales, OpenGL / EGL headless rendering & build toolchain
# ------------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    locales \
    ca-certificates \
    curl \
    gnupg2 \
    lsb-release \
    software-properties-common \
    git \
    git-lfs \
    wget \
    vim \
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    python3 \
    python3-dev \
    python3-pip \
    python3-venv \
    # OpenGL / EGL headless rendering libraries required by WAPR renderer
    libgl1 \
    libgl1-mesa-dev \
    libegl1 \
    libegl1-mesa-dev \
    libgles2-mesa-dev \
    libglvnd0 \
    libglvnd-dev \
    libglx0 \
    libglfw3-dev \
    libglew-dev \
    freeglut3-dev \
    mesa-utils \
    # Computer vision & mesh I/O system libs
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    && locale-gen en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*

# Ensure NVIDIA EGL ICD vendor config is visible inside container for headless EGL
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && \
    printf '{\n  "file_format_version" : "1.0.0",\n  "ICD" : {\n    "library_path" : "libEGL_nvidia.so.0"\n  }\n}\n' \
    > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

# ------------------------------------------------------------------------------
# 2. Install ROS 2 Jazzy Jalisco (Ubuntu 24.04 native, Python 3.12)
# ------------------------------------------------------------------------------
RUN curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
      -o /usr/share/keyrings/ros-archive-keyring.gpg && \
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
      http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
      > /etc/apt/sources.list.d/ros2.list && \
    apt-get update && apt-get install -y --no-install-recommends \
      ros-${ROS_DISTRO}-ros-base \
      ros-${ROS_DISTRO}-vision-msgs \
      ros-${ROS_DISTRO}-geometry-msgs \
      ros-${ROS_DISTRO}-sensor-msgs \
      ros-${ROS_DISTRO}-std-msgs \
      ros-${ROS_DISTRO}-std-srvs \
      ros-${ROS_DISTRO}-visualization-msgs \
      ros-${ROS_DISTRO}-tf2-ros \
      ros-${ROS_DISTRO}-tf2-geometry-msgs \
      ros-${ROS_DISTRO}-message-filters \
      ros-${ROS_DISTRO}-rmw-cyclonedds-cpp \
      ros-${ROS_DISTRO}-rviz2 \
      python3-colcon-common-extensions \
      python3-rosdep \
    && rm -rf /var/lib/apt/lists/*

# ------------------------------------------------------------------------------
# 3. Install uv & create Python 3.12 venv inheriting ROS 2 Jazzy system packages
#    Using --system-site-packages lets `rclpy` & ROS messages work directly with
#    PyTorch cu128, TensorRT 10.x, SAM 3 (Python 3.12), and WAPR without ABI issues.
# ------------------------------------------------------------------------------
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh && \
    uv venv ${VIRTUAL_ENV} --python /usr/bin/python3.12 --system-site-packages

# Core scientific / vision / CAD mesh dependencies
# Note: Our ROS Image codec uses pure NumPy (no cv_bridge ABI lock-in),
# while keeping numpy<2.3 for wide PyTorch / TensorRT / OpenCV / trimesh compatibility.
RUN uv pip install --no-cache \
    "numpy>=1.26,<2.3" \
    scipy \
    pillow \
    pyyaml \
    opencv-python-headless \
    trimesh \
    huggingface-hub \
    pytest

# ------------------------------------------------------------------------------
# 4a. Install Blackwell/Ada PyTorch (CUDA 12.8) in its own cached layer
#     and record exact versions in /etc/torch-constraints.txt so downstream
#     packages cannot silently downgrade CUDA 12.8 PyTorch.
# ------------------------------------------------------------------------------
RUN if [ "${INSTALL_UPSTREAM_MODELS}" = "1" ]; then \
      uv pip install --no-cache \
        torch torchvision --index-url ${PYTORCH_INDEX_URL} && \
      python -c "import torch, torchvision; \
        assert torch.version.cuda and torch.version.cuda.startswith('12.8'), f'Expected CUDA 12.8, got {torch.version.cuda}'; \
        open('/etc/torch-constraints.txt', 'w').write(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\n'); \
        print(f'[OK] Locked torch=={torch.__version__} (CUDA {torch.version.cuda})')" ; \
    else \
      echo "[Dockerfile] Skipping PyTorch cu128 installation (INSTALL_UPSTREAM_MODELS=0)." ; \
    fi

# ------------------------------------------------------------------------------
# 4b. Install TensorRT 10.x, official WAPR (WangYuLin-SEU/WAPR) & Meta SAM 3
# ------------------------------------------------------------------------------
RUN if [ "${INSTALL_UPSTREAM_MODELS}" = "1" ]; then \
      uv pip install --no-cache --extra-index-url ${PYTORCH_INDEX_URL} -c /etc/torch-constraints.txt \
        "tensorrt>=10.0,<11.0" onnx onnxslim pyopengl && \
      # Official WAPR package (WangYuLin-SEU/WAPR, ECCV 2026)
      uv pip install --no-cache --extra-index-url ${PYTORCH_INDEX_URL} -c /etc/torch-constraints.txt \
        -U wapr && \
      # Official Meta SAM 3 (facebookresearch/sam3)
      git clone --depth 1 https://github.com/facebookresearch/sam3.git /opt/third_party/sam3 && \
      uv pip install --no-cache --no-build-isolation --index-strategy unsafe-best-match --extra-index-url ${PYTORCH_INDEX_URL} -c /etc/torch-constraints.txt \
        -e /opt/third_party/sam3 && \
      # Restore NumPy 2.x (required by SciPy/trimesh/OpenCV) & install SAM 3 runtime deps
      uv pip install --no-cache -c /etc/torch-constraints.txt \
        "numpy>=2.0,<2.3" einops pycocotools ; \
    else \
      echo "[Dockerfile] Skipping TensorRT/WAPR/SAM3 installation (INSTALL_UPSTREAM_MODELS=0)." ; \
    fi

# Expose /opt/venv site-packages to system /usr/bin/python3 as well so ROS 2 entrypoints
# always resolve PyTorch/TensorRT/WAPR/SAM3 seamlessly regardless of shebang.
RUN mkdir -p /usr/local/lib/python3.12/dist-packages && \
    echo "/opt/venv/lib/python3.12/site-packages" > /usr/local/lib/python3.12/dist-packages/opt_venv.pth

# ------------------------------------------------------------------------------
# 5. Copy project workspace & build ROS 2 package via colcon
# ------------------------------------------------------------------------------
WORKDIR /workspace

COPY config /workspace/config
COPY scripts /workspace/scripts
COPY assets /workspace/assets
COPY ros2_ws/src /workspace/ros2_ws/src
COPY docker/cyclonedds.xml /etc/cyclonedds.xml
COPY deploy/robot-infra/cyclonedds-lo.xml /etc/ros/cyclonedds.xml
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh

RUN sed -i 's/\r$//' /usr/local/bin/entrypoint.sh && \
    chmod +x /usr/local/bin/entrypoint.sh && \
    mkdir -p /workspace/cache/wapr /workspace/cache/huggingface /workspace/cache/torch /tmp/ros_log && \
    chmod -R a+rX /workspace && \
    chmod 1777 /workspace/cache /workspace/cache/wapr /workspace/cache/huggingface /workspace/cache/torch /workspace/assets /workspace/assets/meshes /tmp/ros_log && \
    bash -c "source /opt/ros/${ROS_DISTRO}/setup.bash && \
      source /opt/venv/bin/activate && \
      cd /workspace/ros2_ws && \
      colcon build --symlink-install" && \
    chmod -R a+rX /workspace/ros2_ws/install /workspace/ros2_ws/build

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["ros2", "launch", "sam3_wapr_pose", "pose_estimation.launch.py"]

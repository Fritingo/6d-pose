"""Pure-NumPy ROS 2 sensor_msgs/Image <-> ndarray conversion utilities.

Avoids binary ABI conflicts between apt-installed `ros-jazzy-cv-bridge`
(compiled against NumPy 1.26) and newer PyTorch/CUDA/TensorRT wheels.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


_ENCODING_SPECS: dict[str, Tuple[np.dtype, int]] = {
    "rgb8": (np.dtype(np.uint8), 3),
    "bgr8": (np.dtype(np.uint8), 3),
    "rgba8": (np.dtype(np.uint8), 4),
    "bgra8": (np.dtype(np.uint8), 4),
    "mono8": (np.dtype(np.uint8), 1),
    "8UC1": (np.dtype(np.uint8), 1),
    "8UC3": (np.dtype(np.uint8), 3),
    "mono16": (np.dtype(np.uint16), 1),
    "16UC1": (np.dtype(np.uint16), 1),
    "32FC1": (np.dtype(np.float32), 1),
    "32FC3": (np.dtype(np.float32), 3),
}


def ros_image_to_numpy(msg) -> np.ndarray:
    """Decode a ROS 2 `sensor_msgs/Image`-compatible message into a NumPy array."""
    encoding = str(msg.encoding)
    if encoding not in _ENCODING_SPECS:
        raise ValueError(
            f"Unsupported ROS Image encoding '{encoding}'. "
            f"Supported: {sorted(_ENCODING_SPECS.keys())}"
        )

    base_dtype, channels = _ENCODING_SPECS[encoding]
    dtype = base_dtype.newbyteorder(">" if getattr(msg, "is_bigendian", 0) else "<")

    height = int(msg.height)
    width = int(msg.width)
    step = int(msg.step)
    row_bytes = width * channels * dtype.itemsize

    if step < row_bytes:
        raise ValueError(f"Invalid ROS Image step={step} < expected row bytes={row_bytes}")

    buf = memoryview(msg.data)
    raw_rows = np.frombuffer(buf, dtype=np.uint8, count=height * step).reshape(height, step)
    packed = np.ascontiguousarray(raw_rows[:, :row_bytes])
    arr = packed.view(dtype=dtype)

    if channels == 1:
        arr = arr.reshape(height, width)
    else:
        arr = arr.reshape(height, width, channels)

    # Convert to native endianness if needed
    if arr.dtype.byteorder not in ("=", "|"):
        arr = arr.astype(base_dtype)
    return arr


def ros_rgb_image_to_rgb8(msg) -> np.ndarray:
    """Decode any supported color ROS Image into contiguous HxWx3 uint8 RGB."""
    arr = ros_image_to_numpy(msg)
    enc = str(msg.encoding)
    if enc == "rgb8":
        return np.ascontiguousarray(arr)
    if enc == "bgr8":
        return np.ascontiguousarray(arr[:, :, ::-1])
    if enc == "rgba8":
        return np.ascontiguousarray(arr[:, :, :3])
    if enc == "bgra8":
        return np.ascontiguousarray(arr[:, :, 2::-1])
    if enc in ("mono8", "8UC1"):
        return np.ascontiguousarray(np.repeat(arr[:, :, None], 3, axis=2))
    if enc == "8UC3":
        return np.ascontiguousarray(arr)
    raise ValueError(f"Encoding '{enc}' cannot be decoded as RGB color image")


def ros_depth_image_to_meters(
    msg,
    depth_scale: float = 0.001,
    min_depth_m: float = 0.05,
    max_depth_m: float = 4.0,
) -> np.ndarray:
    """Decode a ROS depth Image (`16UC1` mm or `32FC1` m) into HxW float32 meters.

    Invalid, non-finite, or out-of-range depths are zeroed out.
    """
    arr = ros_image_to_numpy(msg)
    enc = str(msg.encoding)
    if enc in ("16UC1", "mono16"):
        depth_m = arr.astype(np.float32) * np.float32(depth_scale)
    elif enc == "32FC1":
        depth_m = arr.astype(np.float32, copy=True)
    else:
        raise ValueError(f"Unsupported depth encoding '{enc}' (expected 16UC1 or 32FC1)")

    invalid = (~np.isfinite(depth_m)) | (depth_m < min_depth_m) | (depth_m > max_depth_m)
    depth_m[invalid] = 0.0
    return np.ascontiguousarray(depth_m)


def numpy_to_ros_image(arr: np.ndarray, encoding: str, header, image_cls=None):
    """Encode a NumPy array into a `sensor_msgs/Image` instance."""
    if image_cls is None:
        from sensor_msgs.msg import Image as RosImage

        image_cls = RosImage

    contiguous = np.ascontiguousarray(arr)
    if contiguous.ndim == 2:
        height, width = contiguous.shape
        channels = 1
    elif contiguous.ndim == 3:
        height, width, channels = contiguous.shape
    else:
        raise ValueError(f"Expected 2D or 3D array, got shape {contiguous.shape}")

    msg = image_cls()
    msg.header = header
    msg.height = int(height)
    msg.width = int(width)
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = int(width * channels * contiguous.dtype.itemsize)
    msg.data = contiguous.tobytes()
    return msg

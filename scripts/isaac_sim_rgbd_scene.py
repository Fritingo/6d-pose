#!/usr/bin/env python3
"""Isaac Sim 6.2 Standalone RGB-D + ROS 2 Bridge test scene for Fritingo/robot-infra.

Run inside a Fritingo/robot-infra Selkies Pod (with shared Isaac Sim 6.2 PVC):
    ISAAC_ENABLE_ROS2_BRIDGE=1 launch-isaac-sim --python /home/ubuntu/6d-pose/scripts/isaac_sim_rgbd_scene.py

Publishes standard ROS 2 Jazzy topics via CycloneDDS (`lo` / `127.0.0.1`):
  - /clock          (rosgraph_msgs/msg/Clock)
  - /rgb            (sensor_msgs/msg/Image, rgb8/rgba8)
  - /depth          (sensor_msgs/msg/Image, 32FC1 in meters)
  - /camera_info    (sensor_msgs/msg/CameraInfo)
  - /tf             (world -> /World/SimCamera)
"""

from __future__ import annotations

import argparse
import os
import sys


def parse_args():
    parser = argparse.ArgumentParser(description="Isaac Sim 6.2 RGB-D ROS 2 Bridge scene for 6D Pose")
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim without GUI window")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--usd-object", default="", help="Optional USD path for custom CAD asset")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Respect robot-infra read-only PVC portable root so Kit writes caches to personal PVC
    extra_args = [
        "--/renderer/multiGpu/enabled=false",
        "--/renderer/activeGpu=0",
        "--/exts/omni.kit.telemetry/enabled=false",
    ]
    portable_root = os.environ.get("ISAAC_KIT_PORTABLE_ROOT")
    if portable_root:
        extra_args.extend(["--portable-root", portable_root])

    from isaacsim import SimulationApp  # type: ignore

    simulation_app = SimulationApp(
        {"headless": args.headless, "width": 1280, "height": 720, "extra_args": extra_args}
    )

    import numpy as np
    import omni.graph.core as og  # type: ignore
    import omni.usd  # type: ignore
    from isaacsim.core.api import World  # type: ignore
    from isaacsim.core.api.objects import DynamicCuboid  # type: ignore
    from isaacsim.core.utils.extensions import enable_extension  # type: ignore
    from pxr import Gf, UsdGeom  # type: ignore

    enable_extension("isaacsim.ros2.bridge")
    simulation_app.update()

    world = World(stage_units_in_meters=1.0)
    world.scene.add_default_ground_plane()

    # 1. Spawn metric target object matching demo_box.ply (0.12m x 0.08m x 0.06m, blue)
    if args.usd_object:
        from isaacsim.core.utils.stage import add_reference_to_stage  # type: ignore

        add_reference_to_stage(usd_path=args.usd_object, prim_path="/World/TargetObject")
    else:
        world.scene.add(
            DynamicCuboid(
                prim_path="/World/TargetObject",
                name="demo_box",
                position=np.array([0.50, 0.00, 0.04]),
                scale=np.array([0.12, 0.08, 0.06]),
                color=np.array([0.15, 0.50, 0.92]),
            )
        )

    # 2. Create overhead USD Camera looking down at TargetObject
    stage = omni.usd.get_context().get_stage()
    cam_path = "/World/SimCamera"
    cam_prim = UsdGeom.Camera.Define(stage, cam_path)
    cam_prim.GetFocalLengthAttr().Set(24.0)
    cam_prim.GetHorizontalApertureAttr().Set(20.955)
    xform = UsdGeom.Xformable(cam_prim)
    xform.AddTranslateOp().Set(Gf.Vec3d(0.50, 0.00, 0.78))

    # 3. Build OmniGraph ROS 2 Bridge ActionGraph (/clock, /rgb, /depth, /camera_info, /tf)
    keys = og.Controller.Keys
    og.Controller.edit(
        {"graph_path": "/World/ROS2CameraGraph", "evaluator_name": "execution"},
        {
            keys.CREATE_NODES: [
                ("OnPlaybackTick", "omni.graph.action.OnPlaybackTick"),
                ("ReadSimTime", "isaacsim.core.nodes.IsaacReadSimulationTime"),
                ("PublishClock", "isaacsim.ros2.bridge.ROS2PublishClock"),
                ("CreateRenderProduct", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
                ("RgbHelper", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                ("DepthHelper", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                ("CamInfoHelper", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
                ("PublishTF", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
            ],
            keys.SET_VALUES: [
                ("CreateRenderProduct.inputs:cameraPrim", [cam_path]),
                ("CreateRenderProduct.inputs:width", args.width),
                ("CreateRenderProduct.inputs:height", args.height),
                ("RgbHelper.inputs:topicName", "/rgb"),
                ("RgbHelper.inputs:type", "rgb"),
                ("RgbHelper.inputs:frameId", "sim_camera_optical_frame"),
                ("DepthHelper.inputs:topicName", "/depth"),
                ("DepthHelper.inputs:type", "depth"),
                ("DepthHelper.inputs:frameId", "sim_camera_optical_frame"),
                ("CamInfoHelper.inputs:topicName", "/camera_info"),
                ("CamInfoHelper.inputs:frameId", "sim_camera_optical_frame"),
                ("PublishTF.inputs:targetPrims", [cam_path, "/World/TargetObject"]),
                ("PublishTF.inputs:parentPrim", "/World"),
            ],
            keys.CONNECT: [
                ("OnPlaybackTick.outputs:tick", "PublishClock.inputs:execIn"),
                ("ReadSimTime.outputs:simulationTime", "PublishClock.inputs:timeStamp"),
                ("OnPlaybackTick.outputs:tick", "CreateRenderProduct.inputs:execIn"),
                ("CreateRenderProduct.outputs:execOut", "RgbHelper.inputs:execIn"),
                ("CreateRenderProduct.outputs:renderProductPath", "RgbHelper.inputs:renderProductPath"),
                ("CreateRenderProduct.outputs:execOut", "DepthHelper.inputs:execIn"),
                ("CreateRenderProduct.outputs:renderProductPath", "DepthHelper.inputs:renderProductPath"),
                ("CreateRenderProduct.outputs:execOut", "CamInfoHelper.inputs:execIn"),
                ("CreateRenderProduct.outputs:renderProductPath", "CamInfoHelper.inputs:renderProductPath"),
                ("OnPlaybackTick.outputs:tick", "PublishTF.inputs:execIn"),
                ("ReadSimTime.outputs:simulationTime", "PublishTF.inputs:timeStamp"),
            ],
        },
    )

    world.reset()
    print("[Isaac Sim 6D-Pose Scene] Publishing /clock, /rgb, /depth, /camera_info, /tf ...", flush=True)
    try:
        while simulation_app.is_running():
            world.step(render=True)
    finally:
        simulation_app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

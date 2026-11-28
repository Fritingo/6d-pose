.PHONY: help build build-dev bootstrap verify demo up down logs shell rviz test

help:
	@echo "SAM 3 + FRTPose-WAPR.v2 (ROS 2 Jazzy) Docker Helper"
	@echo "---------------------------------------------------"
	@echo "  make build       - Build full GPU image (CUDA 12.8 + sm_120 + ROS 2 Jazzy + SAM3 + WAPR)"
	@echo "  make build-dev   - Build lightweight image without model downloads (for quick ROS 2 demo/testing)"
	@echo "  make bootstrap   - Verify RTX 5070 Ti (sm_120)/EGL, download WAPR weights & build TensorRT engines"
	@echo "  make verify      - Run GPU / CUDA / TensorRT / EGL / ROS 2 environment diagnostics inside container"
	@echo "  make demo        - Launch zero-hardware synthetic RGB-D + mock pose ROS 2 demo"
	@echo "  make up          - Start production pose_estimator container in background"
	@echo "  make down        - Stop all containers"
	@echo "  make logs        - Tail pose_estimator logs"
	@echo "  make shell       - Open interactive bash shell inside running pose_estimator container"
	@echo "  make rviz        - Start RViz2 visualization container (requires xhost +local:docker on Linux)"
	@echo "  make test        - Run unit tests inside container"

build:
	docker compose build pose_estimator

build-dev:
	docker compose --profile demo build demo_pipeline

bootstrap:
	docker compose --profile setup run --rm bootstrap

verify:
	docker compose --profile setup run --rm bootstrap python3 /workspace/scripts/verify_env.py

demo:
	docker compose --profile demo up --build

up:
	docker compose up -d pose_estimator

down:
	docker compose --profile demo --profile viz --profile setup down

logs:
	docker compose logs -f pose_estimator

shell:
	docker exec -it sam3_wapr_pose_estimator bash

rviz:
	docker compose --profile viz up rviz

test:
	docker compose --profile demo run --rm demo_pipeline pytest /workspace/ros2_ws/src/sam3_wapr_pose/tests -v

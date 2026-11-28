# SAM 3 + FRTPose-WAPR.v2 — Docker + ROS 2 Jazzy 6D 姿態估計與追蹤系統

> 🌐 **線上互動式完整說明網頁（GitHub Pages）**：[https://fritingo.github.io/6d-pose/](https://fritingo.github.io/6d-pose/)（原始檔位於 [`docs/index.html`](docs/index.html)）

本專案整合 **Meta SAM 3**（開詞彙 2D 實例分割）與 **FRTPose-WAPR.v2**（東南大學 `WangYuLin-SEU/WAPR`, ECCV 2026 寬角度零樣本 6D 姿態精修模型），並針對 **Ubuntu 24.04 + NVIDIA RTX 5070 Ti（Blackwell `sm_120`, CUDA 12.8） / RTX 4070 Ti SUPER（`sm_89`）** 完整封裝為 **Docker + ROS 2 Jazzy** 即插即用系統。

---

## 一、系統架構與資料流

```mermaid
flowchart LR
    subgraph Camera["RGB-D 相機 / Demo 模擬器"]
        RGB["/camera/color/image_raw"]
        DEPTH["/camera/aligned_depth_to_color/image_raw"]
        INFO["/camera/color/camera_info (K)"]
        EXT["(選配) /detections_2d (RT-DETR)"]
    end

    subgraph Node["sam3_wapr_pose_node (ROS 2 Jazzy + CUDA 12.8 / TensorRT FP16)"]
        SYNC["ApproximateTimeSynchronizer\n純 NumPy 影像解碼 (無 cv_bridge ABI 衝突)"]
        FSM{"追蹤狀態機\n是否已有穩定追蹤？"}
        S0["Stage 0: SAM 3 Open-Vocab 分割\n(或外部 2D 框)"]
        MQ{"遮罩品質檢查\n面積/填充率/有效深度/連通數"}
        WAPR_M["Stage 1-3: Masked WAPR (7-ch)\n12 假設 → 3x WAPR → 2x SAPR → WBPS"]
        WAPR_U["Stage 1-3: Unmasked WAPR (6-ch)\n反光/遮擋破碎時自動降級使用 2D Box"]
        TRACK["跨幀高速追蹤\n上一幀單一假設 → 2x SAPR (>30 FPS)"]
    end

    subgraph ROS_OUT["ROS 2 輸出與控制"]
        DET3D["/pose_estimation/detections_3d\n(vision_msgs/Detection3DArray)"]
        POSES["/pose_estimation/poses\n(geometry_msgs/PoseArray)"]
        TF["/tf (TF2: camera -> object_*)"]
        MRK["/pose_estimation/markers\n(RViz2 3D BBox + Label)"]
        DBG["/pose_estimation/debug_image\n(RGB + Mask + 3D 框 + XYZ 軸 + FPS)"]
        SRV["Services: reset_tracking / toggle_tracking"]
    end

    RGB --> SYNC
    DEPTH --> SYNC
    INFO --> Node
    EXT -.-> S0
    SYNC --> FSM
    FSM -- "否 / 追蹤遺失 / reset" --> S0
    S0 --> MQ
    MQ -- "遮罩完整" --> WAPR_M
    MQ -- "遮罩破碎或無 Mask" --> WAPR_U
    FSM -- "是 (連續追蹤)" --> TRACK
    WAPR_M --> ROS_OUT
    WAPR_U --> ROS_OUT
    TRACK --> ROS_OUT
    SRV -.-> FSM
```

### 核心工程設計亮點

1. **零 Python ABI 衝突架構**：Ubuntu 24.04 原生 Python 3.12 同時對齊 **ROS 2 Jazzy (`rclpy`)**、**Meta SAM 3 (Python 3.12)** 與 **WAPR (Python 3.10+)**，並使用 `--system-site-packages` 的 `uv` 虛擬環境與純 NumPy ROS 影像解碼器（徹底避開 `ros-jazzy-cv-bridge` 與 NumPy 2.x 的 ABI 崩潰）。
2. **Blackwell RTX 5070 Ti (`sm_120`) 與 Headless EGL 預設配置**：Dockerfile 內建 `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`、`TORCH_CUDA_ARCH_LIST="12.0"`、PyTorch `cu128`、TensorRT 10.x 與 NVIDIA EGL ICD（`/usr/share/glvnd/egl_vendor.d/10_nvidia.json`），無需螢幕即可離屏渲染 CAD 網格。
3. **CAD 公制單位防呆（mm → m）**：`mesh_manager.py` 載入模型時會檢查外接框尺寸，若大於 `2.0 m` 會立即發出明顯警告，避免忘記將毫米單位乘以 `0.001` 導致深度比對失效。
4. **反光 / 遮擋自動降級為 Unmasked WAPR**：`analyze_mask_quality` 會檢查 SAM 3 遮罩面積、填充率、有效深度比例與連通塊數；若遮罩破碎，自動捨棄破碎 Mask 改以 **Unmasked WAPR (`wapr_wo_mask`) + 2D Box** 推論，避免姿態偏移。
5. **雙模式狀態機（初始定位 + 高速跨幀追蹤）**：首次定位採用 `12 hypotheses → 3x WAPR → 2x SAPR → WBPS`；鎖定後自動切換為單假設 `2x SAPR` 追蹤，並在分數過低、位移突變或呼叫 `reset_tracking` Service 時自動回復全局重定位。

---

## 二、專案目錄結構

```text
6d-pose/
├── docker/
│   ├── Dockerfile                 # Ubuntu 24.04 + CUDA 12.8 + ROS 2 Jazzy + EGL + PyTorch cu128 + TRT + WAPR + SAM3
│   ├── entrypoint.sh              # 自動 source ROS 2 / venv / colcon overlay 與 CycloneDDS
│   └── cyclonedds.xml             # 高頻寬 RGB-D 低延遲 DDS 緩衝設定
├── docker-compose.yml             # 定義 pose_estimator / bootstrap / demo_pipeline / rviz 四組服務
├── Makefile                       # 常用一鍵啟動指令
├── .env.example                   # 環境變數範本（複製為 .env 使用）
├── config/
│   ├── objects.yaml               # 目標物體清單（名稱、SAM 3 文字提示、CAD 路徑、公制縮放 scale）
│   ├── pipeline.yaml              # ROS 2 節點參數（Topics、WAPR/SAPR 步數、追蹤與 Unmasked 降級門檻）
│   └── rviz/pose_estimation.rviz  # 預設 RViz2 視覺化介面設定
├── assets/meshes/                 # 放置你的公制 3D CAD 模型（.ply / .obj / .stl）
├── cache/                         # 宿主持久化快取（WAPR 權重 / TensorRT .engine / HF SAM 3 權重）
├── scripts/
│   ├── verify_env.py              # 一鍵檢查 sm_120、PyTorch、TensorRT、EGL、WAPR、SAM3 與 ROS 2
│   ├── bootstrap_models.py        # 執行 wapr.bootstrap 下載權重、建置 TRT Engine 與檢查 HF SAM 3 權限
│   └── generate_demo_mesh.py      # 產生 0.12m x 0.08m x 0.06m 公制測試方塊 demo_box.ply
└── ros2_ws/src/sam3_wapr_pose/    # ROS 2 Jazzy Python 套件
    ├── launch/
    │   ├── pose_estimation.launch.py  # 正式啟動檔（支援後端與 Topic 參數覆寫）
    │   └── demo.launch.py             # 免硬體合成 RGB-D + Mock 姿態估計啟動檔
    ├── sam3_wapr_pose/
    │   ├── pose_node.py               # ROS 2 主節點（同步、發佈 3D 偵測/TF2/Markers/Debug 圖、Services）
    │   ├── demo_rgbd_publisher.py     # 合成旋轉 3D 方塊的 RGB-D + CameraInfo + GT TF2 發布器
    │   ├── pipeline.py                # SAM 3 + WAPR 四階段管線與跨幀追蹤狀態機
    │   ├── mesh_manager.py            # CAD 載入與公制單位防呆檢查
    │   ├── ros_image_utils.py         # 純 NumPy ROS Image 編解碼
    │   ├── geometry_utils.py          # SE(3)/四元數轉換、深度反投影、遮罩品質分析、Debug 繪圖
    │   └── backends/
    │       ├── sam3_segmenter.py      # Meta SAM 3 / External 2D / Mock 分割介面
    │       └── wapr_estimator.py      # WangYuLin-SEU/WAPR (TRT/Torch) / Mock 推論介面
    └── tests/                         # pytest 單元測試與管線整合測試
```

---

## 三、宿主要求（Ubuntu 24.04 + RTX 5070 Ti）

正式 GPU 部署前，請確認 Ubuntu 24.04 宿主已安裝：

1. **NVIDIA Driver ≥ 570**（支援 Blackwell RTX 5070 Ti / CUDA 12.8）：
   ```bash
   nvidia-smi
   ```
2. **Docker Engine & Docker Compose v2**。
3. **NVIDIA Container Toolkit**（讓容器存取 GPU 與 NVIDIA EGL）：
   ```bash
   sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
   sudo nvidia-ctk runtime configure --runtime=docker
   sudo systemctl restart docker
   ```

---

## 四、完整操作說明

### 步驟 0：建立環境變數檔 `.env`

```bash
cp .env.example .env
```

編輯 `.env`，填入以下核心設定：
- `HF_TOKEN`：至 [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3) 申請通過權限後，填入你的 Hugging Face Access Token（若先跑免硬體 Demo 可暫時留空）。
- `ROS_DOMAIN_ID`：設定為與你的機械手臂 / 相機相同的 ROS 2 Domain ID（預設 `42`）。
- `WAPR_BACKEND`：正式 GPU 加速設為 `trt`（TensorRT FP16）；若需除錯可先改為 `torch`。

---

### 路線 A：免硬體 5 分鐘快速驗證（Docker + ROS 2 通訊 + TF2）

即使尚未接上實機 RGB-D 相機或尚未下載數 GB 權重，也能立即驗證整個 Docker 映像、ROS 2 Jazzy Topic、TF2 與 Service 切換流程：

```bash
# 1. 建置輕量 Demo 映像（獨立 tag `sam3-wapr-pose:jazzy-demo`，不覆蓋正式 GPU 映像）並啟動合成 RGB-D 相機 + Mock 6D Pose 節點
docker compose --profile demo up --build
# （或使用 Makefile 捷徑：make demo）
```

開啟**第二個終端機**，進入容器或直接在同一個 `ROS_DOMAIN_ID=42` 的 ROS 2 宿主端檢查通訊：

```bash
# 查看所有 ROS 2 Topics
docker exec -it sam3_wapr_demo ros2 topic list

# 查看 6D 姿態偵測結果 (vision_msgs/Detection3DArray)
docker exec -it sam3_wapr_demo ros2 topic echo /pose_estimation/detections_3d --once

# 監看即時估計頻率 (Hz)
docker exec -it sam3_wapr_demo ros2 topic hz /pose_estimation/poses

# 查看 TF2 座標轉換（相機光學座標系 → 目標物體）
docker exec -it sam3_wapr_demo ros2 run tf2_ros tf2_echo camera_color_optical_frame object_demo_box_0

# 測試 Service：強制重設追蹤（下一幀觸發完整 LOCALIZE，隨後切回 TRACK）
docker exec -it sam3_wapr_demo ros2 service call /pose_estimation/reset_tracking std_srvs/srv/Trigger {}

# 測試 Service：關閉跨幀追蹤（每幀皆執行完整重定位）
docker exec -it sam3_wapr_demo ros2 service call /pose_estimation/toggle_tracking std_srvs/srv/SetBool "{data: false}"

# 執行完整單元測試與管線自動化測試
make test
```

> **提示（RViz2 視覺化）**：在 Linux 桌面環境下執行 `xhost +local:docker && make rviz`，即可直接看到 `gt_demo_box`（真值 TF）、`object_demo_box_0`（估計 TF）、3D 外接框 Marker 與 `/pose_estimation/debug_image` 疊加畫面！

---

### 路線 B：RTX 5070 Ti 正式 GPU 部署（SAM 3 + WAPR TensorRT FP16）

#### 1. 建置完整 GPU Docker 映像

```bash
# 預設 INSTALL_UPSTREAM_MODELS=1，會安裝 PyTorch cu128 (sm_120)、TensorRT 10.x、WAPR、SAM 3 與 ROS 2 Jazzy
make build
# 等同於：docker compose build pose_estimator
```

#### 2. 執行一次性 Bootstrap（環境檢查 + 權重下載 + TensorRT 引擎建置）

所有下載的權重與編譯出的 `.engine` 皆會持久化寫入宿主機的 `./cache/` 目錄，重啟容器無需重複下載與編譯：

```bash
make bootstrap
# 等同於：docker compose --profile setup run --rm bootstrap
```

若要同時預先快取 SAM 3 權重，可執行：

```bash
docker compose --profile setup run --rm bootstrap \
  python3 /workspace/scripts/bootstrap_models.py --features core --build-trt --prefetch-sam3
```

**驗證項目**：終端機會依序印出：
- `PyTorch` 支援清單包含 `sm_120` 且偵測到 `NVIDIA GeForce RTX 5070 Ti`
- `TensorRT` 正常載入
- `eglinfo` 偵測到 `NVIDIA` 離屏 EGL 渲染能力
- `./cache/wapr/weights/` 下存在 `wapr_w_mask.pth`、`wapr_wo_mask.pth`、`sapr.pth`、`wbps.pth` 及 TensorRT `.engine`
- `facebook/sam3` Hugging Face 存取權限驗證通過

#### 3. 放入目標 CAD 模型並設定 `config/objects.yaml`

將目標物體的 `.ply` / `.obj` / `.stl` 放入 `./assets/meshes/`，並編輯 `config/objects.yaml`：

```yaml
objects:
  - name: "gear_housing"
    class_id: "1"
    text_prompt: "silver aluminum gear housing"   # 提供給 Meta SAM 3 的開詞彙提示詞
    mesh_path: "/workspace/assets/meshes/gear_housing.ply"
    scale: 0.001   # ★ 若 CAD 為毫米(mm)務必填 0.001；若已為公尺(m)則填 1.0
    enabled: true
```

#### 4. 啟動正式 6D 姿態估計 ROS 2 容器

```bash
# 背景啟動（掛載 host 網路與 GPU）
make up
# 查看即時推論日誌（含 FPS、延遲 ms、LOCALIZE/TRACK 狀態）
make logs
```

---

## 五、ROS 2 通訊介面規格表

### 1. 訂閱 Topics（輸入）

| Topic 名稱（預設） | 型別 | 說明 |
|---|---|---|
| `/camera/color/image_raw` | `sensor_msgs/Image` | 支援 `rgb8` / `bgr8` / `rgba8` / `bgra8` |
| `/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/Image` | 與 RGB 對齊之深度圖，支援 `16UC1`（mm，預設 `depth_scale=0.001`）或 `32FC1`（m） |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | 相機內參矩陣 $K$（3×3） |
| `/detections_2d` *(選配)* | `vision_msgs/Detection2DArray` | 當 `use_external_det2d: true` 或 `sam3_backend: external_only` 時接收外部 RT-DETR 2D 框 |

### 2. 發佈 Topics 與 TF2（輸出）

| Topic / TF | 型別 | 說明 |
|---|---|---|
| `/pose_estimation/detections_3d` | `vision_msgs/Detection3DArray` | 標準 3D 姿態、WBPS 分數、Class ID 與 3D 尺寸（可直接對接 MoveIt 2 / Isaac ROS） |
| `/pose_estimation/poses` | `geometry_msgs/PoseArray` | 精簡 6D 姿態陣列（平移為公尺，旋轉為四元數） |
| `/pose_estimation/markers` | `visualization_msgs/MarkerArray` | RViz2 3D 外接框（藍=LOCALIZE、綠=TRACK、橘=UNMASKED_FALLBACK）與文字標籤 |
| `/pose_estimation/debug_image` | `sensor_msgs/Image` (`rgb8`) | 疊加 SAM 3 遮罩、2D 框、投影 3D 框、RGB=XYZ 座標軸與即時 FPS/延遲 HUD |
| `/tf` (`TF2`) | `geometry_msgs/TransformStamped` | 發佈 `<camera_frame> → object_<name>_<instance_id>` |

### 3. ROS 2 Services（動態控制）

| Service 名稱 | 型別 | 功能 |
|---|---|---|
| `/pose_estimation/reset_tracking` | `std_srvs/srv/Trigger` | 清除追蹤狀態，強制下一幀執行完整 SAM 3 + 12 假設 WAPR 重定位 |
| `/pose_estimation/toggle_tracking` | `std_srvs/srv/SetBool` | `true` 開啟高速跨幀追蹤（2×SAPR）；`false` 切回逐幀完整定位 |

---

## 六、實體 RGB-D 相機串接範例

由於容器預設使用 `network_mode: host` 與相同 `ROS_DOMAIN_ID`，只要在宿主機或另一個容器啟動相機驅動即可直接互通：

### Intel RealSense D435i / D455（開箱即用，Topic 完全對齊預設值）

```bash
ros2 launch realsense2_camera rs_launch.py \
  align_depth.enable:=true \
  rgb_camera.color_profile:=640x480x30 \
  depth_module.depth_profile:=640x480x30
```

### 自訂相機 Topic（如 Orbbec / ZED）

修改 `config/pipeline.yaml` 中的 `rgb_topic`、`depth_topic`、`camera_info_topic`，或在啟動指令覆寫：

```bash
docker compose run --rm pose_estimator \
  ros2 launch sam3_wapr_pose pose_estimation.launch.py \
  rgb_topic:=/zed/zed_node/rgb/image_rect_color \
  depth_topic:=/zed/zed_node/depth/depth_registered \
  camera_info_topic:=/zed/zed_node/rgb/camera_info
```

### 與 RT-DETR 串接（純 Unmasked WAPR 模式，跳過 SAM 3）

若產線已部署高速 RT-DETR 並發佈 `/detections_2d`（`vision_msgs/Detection2DArray`），可將 `.env` 設為 `SAM3_BACKEND=external_only` 並於 `config/pipeline.yaml` 啟用 `use_external_det2d: true`，管線將直接把 RT-DETR 2D 框送入 **Unmasked WAPR (`wapr_wo_mask`)**，大幅降低前級延遲並避免反光遮罩破碎。

---

## 七、效能調優與避坑指南

| 常見問題 / 情境 | 解決方式 |
|---|---|
| **RTX 5070 Ti 出現 `Unsupported SM architecture` 或 `no kernel image`** | 確認 `.env` 中 `TORCH_CUDA_ARCH_LIST=12.0` 且使用 PyTorch `cu128`；執行 `make verify` 檢查 `torch.cuda.get_arch_list()` 是否包含 `sm_120`。 |
| **容器內 OpenGL / EGL 離屏渲染報錯** | 確認宿主已安裝 `nvidia-container-toolkit`，且 `docker-compose.yml` 保留 `NVIDIA_DRIVER_CAPABILITIES=all`、`PYOPENGL_PLATFORM=egl` 與 `capabilities: [gpu, graphics, compute, utility]`。執行 `make verify` 確認 `eglinfo` 顯示 NVIDIA。 |
| **3D 框完全偏移或深度對不起來** | 90% 為 CAD 單位錯誤（匯出為 mm 卻未縮放）。檢查容器啟動 log 是否有 `WAPR strictly requires METERS` 警告，並於 `config/objects.yaml` 設定 `scale: 0.001`。 |
| **金屬反光物體造成 SAM 3 遮罩破洞** | 確認 `config/pipeline.yaml` 中 `enable_unmasked_fallback: true`，並可微調 `min_mask_fill_ratio`（預設 `0.18`）與 `min_valid_depth_ratio`（預設 `0.25`），讓破碎遮罩自動降級至 Unmasked WAPR。 |
| **機械手臂高速夾取需要 > 30 FPS** | 保持 `tracking_enabled: true`、`wapr_backend: trt`、`tracking_sapr_steps: 2`，正式部署時可將 `publish_debug_image: false` 節省影像繪製與 DDS 傳輸開銷。 |
| **與跨主機或 ROS 1 Noetic 系統整合** | 跨主機 ROS 2 請統一 `ROS_DOMAIN_ID` 並檢查防火牆 UDP 多播或於 `docker/cyclonedds.xml` 加入 `<Peers>`；若需對接舊版 ROS 1 Noetic 機械手臂，請於同主機另起一個 `ros1_bridge` 容器橋接 `/pose_estimation/poses` 與 `/tf`。 |

---

## 八、Isaac Sim 6.2 交互與 `Fritingo/robot-infra` 合併部署指南

經完整比對 [Fritingo/robot-infra](https://github.com/Fritingo/robot-infra)（Ubuntu 24.04 + Selkies v2.2.1 + ROS 2 Jazzy + MoveIt 2 + CycloneDDS `lo` + `mig-podman` + `launch-isaac-sim` 6.2 + RTX PRO 6000 Blackwell `+gfx` MIG），**本專案與 `robot-infra` 100% 相容且可直接合併使用**：

| 比對面向 | `Fritingo/robot-infra` (v3) | 本專案 (`Fritingo/6d-pose`) | 合併方式 |
|---|---|---|---|
| **OS / ROS 2 / DDS** | Ubuntu 24.04 · ROS 2 Jazzy · CycloneDDS (`/etc/ros/cyclonedds.xml`, `lo` + `127.0.0.1`) | Ubuntu 24.04 · ROS 2 Jazzy · CycloneDDS | `entrypoint.sh` 自動尊重外部注入的 `CYCLONEDDS_URI`，並內建 `/etc/ros/cyclonedds.xml` 備援 |
| **GPU / MIG / EGL** | RTX PRO 6000 Blackwell (`sm_120`) `+gfx` MIG；`mig-podman` 自動掛載 `libEGL_nvidia.so*` 與 `10_nvidia.json` | PyTorch `cu128` (`sm_89`/`sm_120`) + `PYOPENGL_PLATFORM=egl` + TensorRT 10.x | 透過 `mig-podman` 共享同一片 `+gfx` MIG 離屏 EGL 與 CUDA |
| **安全基線** | 非 Root `UID 1000`、`privileged: false`、Rootless Podman | 支援 `UID 1000` 執行（`HOME=/tmp`、`ROS_LOG_DIR=/tmp/ros_log`、可寫權限） | 完全符合非特權 K8s Pod 安全策略 |
| **Isaac Sim 6.2 介面** | `ISAAC_ENABLE_ROS2_BRIDGE=1 launch-isaac-sim` 發佈 `/clock`、`/rgb` (`rgba8`)、`/depth` (`32FC1` m, `+inf`)、`/camera_info`、`/tf` | [isaac_sim.launch.py](ros2_ws/src/sam3_wapr_pose/launch/isaac_sim.launch.py) + `use_sim_time:=true` + `output_frame:=world` | 自動解碼 `rgba8` 與 `32FC1(+inf)`，透過 TF2 轉換至 `world`/`base_link` 供 MoveIt 2 夾取 |

### 合併方式 1（推薦）：在 `robot-infra` Pod 內透過 `mig-podman` 與 Isaac Sim 6.2 並跑

```bash
# 1. 純內網離線搬移（在有網機器匯出映像與權重快取，再傳入 robot-infra 個人 PVC ~/6d-pose）
docker save sam3-wapr-pose:jazzy-cu128 -o sam3-wapr-pose-jazzy-cu128.tar
# 進入 robot-infra Selkies 終端機匯入：
podman load -i sam3-wapr-pose-jazzy-cu128.tar

# 2. 終端機 A：啟動 Isaac Sim 6.2（使用本專案內附的 ROS 2 RGB-D 測試場景）
ISAAC_ENABLE_ROS2_BRIDGE=1 launch-isaac-sim --python ~/6d-pose/scripts/isaac_sim_rgbd_scene.py

# 3. 終端機 B：使用 mig-podman 啟動 6D 姿態節點（自動透傳 +gfx MIG、EGL 與 lo CycloneDDS）
cd ~/6d-pose
AIRGAPPED_OFFLINE=1 OUTPUT_FRAME=world ./deploy/robot-infra/run-in-mig-podman.sh
```

### 合併方式 2：作為 K8s Sidecar 容器（`deploy/robot-infra/k8s-sidecar-patch.yaml`）

若需常駐於 `robot-infra` 的 `selkies` Deployment 內，可參考 [deploy/robot-infra/k8s-sidecar-patch.yaml](deploy/robot-infra/k8s-sidecar-patch.yaml) 加入 Kustomize Patch（共享同一個 Pod 的 `lo`、`127.0.0.1` CycloneDDS、`/dev/shm` 與個人 PVC）。

### 跨 Pod `ros-bridge`（Zenoh WSS）建議過濾規則

若要透過 `robot-infra` 的 `ros-bridge` 將 6D 姿態分享給其他 Pod 或實體機械手臂，建議只橋接輕量姿態與 TF2（避免 921 KB 未壓縮 Debug 影像佔滿 WSS 頻寬）：

```bash
ros-bridge serve --allow '^/pose_estimation/(detections_3d|poses|markers|reset_tracking|toggle_tracking)$|^/tf$|^/tf_static$'
```

### Isaac Sim + `robot-infra` 協定自動化驗證測試（免實機 Isaac Sim 即可先驗）

```bash
# 1. 單元測試（含 Isaac Sim rgba8 / 32FC1 +inf / world TF2 組合測試，共 9 項）
make test

# 2. 模擬 Isaac Sim 6.2（/clock + rgba8 + 32FC1(+inf) + TF2）+ robot-infra lo CycloneDDS 自動驗證
make test-isaac-sim
```


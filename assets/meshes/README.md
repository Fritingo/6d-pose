# CAD Meshes Directory (`assets/meshes/`)

請將目標物體的 3D CAD 模型（支援 `.ply`、`.obj`、`.stl`）放置於此目錄，並在 `config/objects.yaml` 中註冊對應的 `mesh_path`、`text_prompt` 與 `scale`。

## 公制單位提醒（極重要）

- **WAPR 嚴格要求輸入 3D Mesh 為公尺（meter）單位**。
- 若你的 CAD 檔案來自 SolidWorks / Creo / STEP 轉出且單位為**毫米（mm）**，務必於 `config/objects.yaml` 將該物體的 `scale` 設為 `0.001`。
- 建議提供含頂點顏色或貼圖的 `.ply` / `.obj` 模型以提升 RGB-D 渲染比對精度；無紋理金屬工件亦可使用純幾何 `.ply`（深度通道仍提供精確幾何對齊）。

## Demo 模型

執行 Demo 模式時，腳本 `scripts/generate_demo_mesh.py` 會自動於此目錄產生 `demo_box.ply`（0.12 m × 0.08 m × 0.06 m 公制測試方塊）。

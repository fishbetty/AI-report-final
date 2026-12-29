# AI-report-final：YOLOv5 口罩配戴偵測（Google Colab 實戰）

**組員**：林巧芝（11224213）、林品妤（11224216）

本專案使用 **Google Colab** 掛載 Google Drive，匯入 Roboflow 匯出的 YOLOv5 PyTorch 格式口罩資料集，完成資料解壓縮、目錄結構確認、`data.yaml` 品質檢查與資料數量統計，並接續進行 YOLOv5 模型訓練、驗證與推論展示。

---

## 📌 專案亮點與目標
- **多類別口罩狀態辨識**：區分正確配戴（`with_mask`）、未配戴（`without_mask`）與配戴不當（`mask_weared_incorrect`）。
- **端到端雲端工作流**：從 Google Drive 掛載、解壓縮、結構驗證到 `train.py` / `detect.py`，皆可在 Colab GPU 環境重現。
- **結果可追溯**：保留訓練曲線圖、混淆矩陣與推論實作畫面，方便期末報告檢視模型收斂與誤判情形。

---

## 📁 專案檔案
| 檔案名稱 | 說明 |
| :--- | :--- |
| `YOLOv5_Mask_Detection.ipynb` | Colab 資料匯入、檢查、訓練與推論筆記本 |
| `README.md` | 專案說明文件與操作紀錄 |

---

## 🛠️ 環境準備
1. 前往 [Google Colab](https://colab.research.google.com/) 開啟或建立新的筆記本（Notebook）。
2. 設定 GPU 加速：點選上方選單 **`執行階段` → `變更執行階段類型` → 硬體加速器選擇 `GPU`**（例如 Tesla T4），避免退回 CPU 導致訓練時間大幅拉長。
3. 確認 Google Drive 中已放置壓縮檔 `Mask Detection.v3i.yolov5pytorch.zip`。

---

## 📊 資料集資訊
- **來源壓縮檔**：`/content/drive/MyDrive/Mask Detection.v3i.yolov5pytorch.zip`
- **解壓縮位置**：`/content/mask_dataset`
- **類別數量（`nc`）**：`3`
- **類別名稱（`names`）**：`['mask_weared_incorrect', 'with_mask', 'without_mask']`
- **`data.yaml` 路徑設定**：
  - `train`：`../train/images`
  - `val`：`../valid/images`
  - `test`：`../test/images`

### 🗂️ 資料夾結構
```text
mask_dataset/
├── README.roboflow.txt
├── README.dataset.txt
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
 ```

    
## 🚀 操作流程
1. 掛載 Google Drive 並解壓縮資料集

```Python
import os
import zipfile
from google.colab import drive

drive.mount('/content/drive')

# Google Drive 中現有的口罩資料集
zip_path = "/content/drive/MyDrive/Mask Detection.v3i.yolov5pytorch.zip"

# 確認檔案是否存在
if not os.path.exists(zip_path):
    raise FileNotFoundError("找不到口罩資料集 ZIP")

print("找到資料集！")

# 建立解壓縮位置
extract_path = "/content/mask_dataset"
os.makedirs(extract_path, exist_ok=True)

# 解壓縮
with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall(extract_path)

print("解壓縮成功！")
print("資料集位置：", extract_path)
```


2. 確認資料夾結構

```Python
import os

root = "/content/mask_dataset"

for current_path, dirs, files in os.walk(root):
    level = current_path.replace(root, "").count(os.sep)

    if level > 2:
        dirs[:] = []
        continue

    indent = "    " * level
    print(indent + os.path.basename(current_path) + "/")

    for file in files[:5]:
        print(indent + "    " + file)
       ```
       
3. 讀取並檢查 data.yaml
```Python
import yaml

yaml_path = "/content/mask_dataset/data.yaml"

with open(yaml_path, "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

print("===== 資料集設定 =====")
print("類別數量：", data["nc"])
print("類別名稱：", data["names"])
print("訓練資料：", data.get("train"))
print("驗證資料：", data.get("val"))
print("測試資料：", data.get("test"))
```

4. 檢查各切分資料數量
```Python
import glob
import os

root = "/content/mask_dataset"
for split in ["train", "valid", "val", "test"]:
    img_dir = os.path.join(root, split, "images")
    lbl_dir = os.path.join(root, split, "labels")
    if os.path.exists(img_dir):
        imgs = glob.glob(os.path.join(img_dir, "*"))
        lbls = glob.glob(os.path.join(lbl_dir, "*.txt")) if os.path.exists(lbl_dir) else []
        print(f"{split}: images={len(imgs)}, labels={len(lbls)}")
```
5. 下載 YOLOv5 並開始訓練
執行前請先於 Colab 上方選單確認 執行階段 → 變更執行階段類型 → 硬體加速器為 GPU（如 T4 GPU），並將 yolov5/models/yolov5s.yaml 的類別數修改為 nc: 3（與 data.yaml 一致）：
```bash
%cd /content
!git clone [https://github.com/ultralytics/yolov5](https://github.com/ultralytics/yolov5)
%cd /content/yolov5
%pip install -qr requirements.txt

!WANDB_MODE=disabled python3 train.py \
  --img 640 \
  --batch 16 \
  --epochs 100 \
  --data /content/mask_dataset/data.yaml \
  --cfg models/yolov5s.yaml \
  --weights yolov5s.pt \
  --project /content/drive/MyDrive/runs/train \
  --exist-ok
  ```

訓練完成後，最佳權重會儲存於：

Plaintext
/content/drive/MyDrive/runs/train/exp/weights/best.pt

6. 模型推論
```Bash
%cd /content/yolov5
!python3 detect.py \
  --weights /content/drive/MyDrive/runs/train/exp/weights/best.pt \
  --source /content/mask_dataset/test/images
  ```
## 訓練曲線圖
  <img width="2400" height="1200" alt="image" src="https://github.com/user-attachments/assets/15d287f7-80b3-40a9-be60-18171d448cea" />

## 混淆矩陣
<img width="3000" height="2250" alt="image" src="https://github.com/user-attachments/assets/e2d51538-2c8b-452e-88e6-bba989b25a4f" />


## 實作結果
<img width="794" height="578" alt="image" src="https://github.com/user-attachments/assets/9059c145-2d78-4810-921e-b797c3fe32eb" />

##  📚 參考資料

Colab训练YOLO v5实现口罩检测 - 析模界 https://www.topcfd.cn/18020/

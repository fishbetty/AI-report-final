# AI-report-final
#11224213林巧芝11224216林品妤
# YOLOv5 口罩偵測 (Google Colab 實戰)

---

## 🛠️ 環境準備

1. 前往 [Google Colab](https://colab.research.google.com/) 建立新的筆記本（Notebook）。
2. 設定 GPU 加速：
   點選上方選單 **`執行階段` → `變更執行階段類型` → 硬體加速器選擇 `GPU`**。

---

# YOLOv5 口罩配戴偵測（Google Colab 實戰）

本專案使用 **Google Colab** 掛載 Google Drive，匯入 Roboflow 匯出的 YOLOv5 PyTorch 格式口罩資料集，完成資料解壓縮、目錄結構確認、`data.yaml` 品質檢查與資料數量統計，並接續進行 YOLOv5 模型訓練與推論。

## 📁 專案檔案
* `YOLOv5_Mask_Detection.ipynb`：Colab 資料匯入、檢查、訓練與推論筆記本
* `README.md`：專案說明文件

## 📊 資料集資訊
* **來源壓縮檔**：`/content/drive/MyDrive/Mask Detection.v3i.yolov5pytorch.zip`
* **解壓縮位置**：`/content/mask_dataset`
* **類別數量（`nc`）**：`3`
* **類別名稱（`names`）**：`['mask_weared_incorrect', 'with_mask', 'without_mask']`
* **`data.yaml` 路徑設定**：
  * `train`：`../train/images`
  * `val`：`../valid/images`
  * `test`：`../test/images`

## 🗂️ 資料夾結構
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
       

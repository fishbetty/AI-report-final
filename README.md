# AI-report-final
#11224213林巧芝11224216林品妤
# YOLOv5 口罩偵測 (Google Colab 實戰)

本專案示範如何利用 **Google Colab** 的免費 GPU 資源，訓練 **YOLOv5** 模型來實現人臉口罩配戴偵測（辨識 `mask` 與 `no-mask`）。

---

## 🛠️ 環境準備

1. 前往 [Google Colab](https://colab.research.google.com/) 建立新的筆記本（Notebook）。
2. 設定 GPU 加速：
   點選上方選單 **`執行階段` → `變更執行階段類型` → 硬體加速器選擇 `GPU`**。

---

## 🚀 操作步驟

### 1. 掛載 Google 雲端硬碟
為了避免 Colab 連線中斷後資料遺失，先將工作目錄切換至 Google Drive：

```python
from google.colab import drive
import os

drive.mount('/content/drive')
os.chdir("/content/drive/MyDrive/Colab Notebooks")


###** 1. 掛載 Google 雲端硬碟**
為了避免 Colab 連線中斷後資料遺失，先將工作目錄切換至 Google Drive：

```python
from google.colab import drive
import os

drive.mount('/content/drive')
os.chdir("/content/drive/MyDrive/Colab Notebooks")

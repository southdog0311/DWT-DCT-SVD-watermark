# DWT-DCT-SVD-watermark

結合 DWT、DCT 與 SVD 的影像浮水印嵌入、擷取及影像處理評估實驗。

## 專案導覽與使用方式

`embed.py` 嵌入浮水印，`extract.py` 擷取浮水印，`attack.py` 包含雜訊、濾波、旋轉、裁切、壓縮與品質比較程式。

```powershell
python -m pip install numpy scipy matplotlib opencv-python PyWavelets scikit-image
python embed.py
python extract.py
python attack.py
```

執行前將原圖放入 `origin_image/`，並準備根目錄浮水印 `7.1.03.tiff`。輸出目錄為 `watered_image/` 與 `extract_image/`，原圖及浮水印素材需自行提供。

程式預設原圖 512×512、浮水印 128×128、區塊大小 64 與強度係數 0.1。原圖與輸出以目錄列舉順序配對，執行前需核對檔案順序。演算法效果與評估數值需以實際資料重新執行確認。

## 既有專案說明

# DWT-DCT-SVD-watermark

將圖片加入浮水印後，對其進行攻擊
將浮水印取出並進行評估

## 文件依據

本文件依公開主分支的目錄、既有文件與可讀取原始碼整理。上述指令與操作流程尚待實際環境驗證。

[GitHub 專案](https://github.com/southdog0311/DWT-DCT-SVD-watermark)

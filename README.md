# ai_1243

Streamlit iris 分類模型預測 APP。

## 功能

- 支援 `KNN`、`羅吉斯迴歸`、`高斯貝葉斯`、`XGBoost`
- 可透過 4 個滑桿輸入 iris 特徵
- 會先套用 `scaler_iris.joblib`，若不存在則使用 `scaler.joblib`
- 顯示預測結果與模型資訊

## 安裝

```powershell
python -m pip --python .\.venv\Scripts\python.exe install streamlit scikit-learn==1.6.1 xgboost joblib numpy
```

## 啟動

```powershell
.\start_app.bat
```

啟動後開啟 `http://127.0.0.1:8501`

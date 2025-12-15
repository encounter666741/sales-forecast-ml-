# 销售预测脚本使用说明

本仓库包含单一入口脚本 `sales_forecast_excel.py`，用于从 Excel（xlsx/xlsm）读取数据，进行清洗、特征工程、训练与评估（时间序列交叉验证），并可选进行多模型调参。

## 环境准备（Windows + PowerShell）

```powershell
# 进入项目目录后，启用已有虚拟环境（已存在 .venv）
& .\.venv\Scripts\Activate.ps1

# 如需创建环境（可选）
# python -m venv .venv; & .\.venv\Scripts\Activate.ps1
# python -m pip install -U pip
# pip install pandas numpy scikit-learn joblib openpyxl
# 可选：pip install lightgbm xgboost
```

## 基本用法

```powershell
# 训练 + 时间序列交叉验证（默认从 train.xlsm 或 train.xlsx 读取）
.\.venv\Scripts\python.exe -u sales_forecast_excel.py --repeat 5
```

- 数据文件：优先使用 `train.xlsm`，否则使用 `train.xlsx`。
- 交叉验证：使用 `TimeSeriesSplit`；`--repeat` 控制多次评估并取均值。

## 关键参数

- `--train <path>`：指定训练数据路径（xlsx/xlsm）。
- `--val <path>`：指定验证数据路径（可选）。
- `--imputation <method>`：缺失值处理方法（默认 `forward_fill_knn`）：
  - `median`：简单中位数填充（快速，基准）
  - `forward_fill`：前向填充（保持时间序列连续性）
  - `knn`：KNN插补器（捕捉特征间关联）
  - `forward_fill_knn`：混合方案（时间连续性 + 多元相关性，推荐）
- `--select-features`：基于重要性做特征选择（可配合 `--top-k`）。
- `--tune` 与 `--models rf,lightgbm,xgboost`：进行多模型随机搜索调参。
- `--n-iter <int>`：调参迭代次数（默认 10）。
- `--base-seed <int>` 与 `--repeat <int>`：复现实验并统计稳定性。
- `--no-save`：不保存任何模型/特征/预测等产物（仅内存评估）。

## 示例命令

```powershell
# 仅评估，不落地任何文件（使用默认 forward_fill_knn 缺失值处理）
.\.venv\Scripts\python.exe -u sales_forecast_excel.py --repeat 3 --no-save

# 使用 KNN 插补进行评估
.\.venv\Scripts\python.exe -u sales_forecast_excel.py --repeat 1 --imputation knn

# 选择特征（前 15 个），并保存模型与特征（默认会保存）
.\.venv\Scripts\python.exe -u sales_forecast_excel.py --select-features --top-k 15

# 多模型调参（RF + LightGBM + XGBoost）并评估，使用前向填充缺失值
.\.venv\Scripts\python.exe -u sales_forecast_excel.py --tune --models rf,lightgbm,xgboost --n-iter 20 --imputation forward_fill
```

## 产物说明（未使用 --no-save 时）

- 模型与编码器：`sales_model.pkl`, `encoders.pkl`
- 特征选择结果：`selected_features.pkl`
- 多模型调参：`sales_model_<model>_tuned.pkl`
- 验证/预测结果（提供 `--val` 且包含 T1 或用于未来预测）：`future_week_prediction.xlsx`


## 清理产物

```powershell
if (Test-Path "cv_plots") { Remove-Item -Recurse -Force "cv_plots" }
$files = @("encoders.pkl","sales_model.pkl","sales_model_lightgbm_tuned.pkl",
  "sales_model_rf_tuned.pkl","sales_model_tuned.pkl","sales_model_xgboost_tuned.pkl",
  "selected_features.pkl","future_week_prediction.xlsx")
foreach ($f in $files) { if (Test-Path $f) { Remove-Item -Force $f } }
```

## 缺失值处理策略

脚本支持4种缺失值处理方法，通过 `--imputation` 参数选择：

1. **median**：简单中位数填充。快速但忽略时间序列结构和特征相关性。
2. **forward_fill**：前向填充（ffill）。保持时间序列的连续性，适合有强时间依赖的数据。
3. **knn**：KNN插补器（5个邻居，距离加权）。基于特征间关联填充缺失值，捕捉多元结构。
4. **forward_fill_knn**（默认）：混合策略。先做前向填充保持时间连续性，再对残余缺失用KNN填充，结合两者优点。

此外，脚本自动添加**缺失指示列**（如 `F1_missing`）保留原始缺失信息，允许模型学习缺失本身的预测价值。

## 备注

- 读取引擎使用 `openpyxl`，确保安装。
- 分类列完全缺失会自动跳过编码；时间序列特征包含多阶滞后、滚动均值、月底标记等。
- 评估采用时间序列交叉验证；调参使用 `RandomizedSearchCV` + `TimeSeriesSplit`。

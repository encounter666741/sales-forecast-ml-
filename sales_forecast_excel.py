# sales_forecast_excel.py
from sklearn.model_selection import TimeSeriesSplit
import argparse
import logging
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.model_selection import RandomizedSearchCV
from sklearn.impute import KNNImputer
import joblib
import os
from typing import Dict, Tuple, Optional
import random
import re
try:
    import lightgbm as lgb
except Exception:
    lgb = None
try:
    import xgboost as xgb
except Exception:
    xgb = None

# ------------------ 1. 数据清洗 ------------------
def clean_data(df, remove_outliers: bool = True, outlier_std: float = 3.0, imputation_method: str = 'forward_fill_knn'):
    """
    清洗数据，处理缺失值、类型转换、离群值检测
    
    参数：
    - remove_outliers: 是否使用离群值检测并标记/删除异常值
    - outlier_std: 离群值阈值（Z-score），默认 3.0（超出±3σ 认定为离群值）
    - imputation_method: 缺失值填充方法
      * 'median'：简单中位数填充
      * 'forward_fill'：前向填充（时间序列）
      * 'knn'：KNN 插补（5 近邻）
      * 'forward_fill_knn'：先前向填充，后 KNN；推荐
    """
    df = df.copy()

    # 1. 日期处理
    if 'F10' in df.columns:
        df['F10'] = pd.to_datetime(df['F10'], errors='coerce')

    # 2. 连续特征清洗（缺失值处理 + 离群值处理）
    continuous_cols = ['F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F9']
    continuous_cols = [c for c in continuous_cols if c in df.columns]
    
    if continuous_cols:
        # 转换为数值型
        for col in continuous_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 记录缺失信息（添加缺失标记列）
        for col in continuous_cols:
            missing_mask = df[col].isnull()
            if missing_mask.sum() > 0:
                df[f'{col}_missing'] = missing_mask.astype(int)
        
        # 缺失值填充
        if imputation_method == 'forward_fill':
            # 前向填充：适合时间序列（用前一个值填充）
            for col in continuous_cols:
                df[col] = df[col].fillna(method='ffill')
                df[col] = df[col].fillna(df[col].median())  # 开头缺失用中位数
        elif imputation_method == 'knn':
            # KNN 插补：用 5 个最近邻的均值填充
            imputer = KNNImputer(n_neighbors=5, weights='distance')
            df[continuous_cols] = imputer.fit_transform(df[continuous_cols])
        elif imputation_method == 'forward_fill_knn':
            # 先前向填充，再 KNN（推荐）
            for col in continuous_cols:
                df[col] = df[col].fillna(method='ffill')
            remaining_missing = df[continuous_cols].isnull().sum().sum()
            if remaining_missing > 0:
                imputer = KNNImputer(n_neighbors=5, weights='distance')
                df[continuous_cols] = imputer.fit_transform(df[continuous_cols])
        else:  # 'median'
            # 简单中位数填充
            for col in continuous_cols:
                df[col] = df[col].fillna(df[col].median())
        
        # 离群值检测与处理
        if remove_outliers:
            for col in continuous_cols:
                valid_vals = df[col].dropna()
                if len(valid_vals) > 0:
                    mean = valid_vals.mean()
                    std = valid_vals.std()
                    if std > 0:
                        outlier_mask = np.abs((df[col] - mean) / std) > outlier_std
                        if outlier_mask.sum() > 0:
                            median = valid_vals.median()
                            n_replaced = outlier_mask.sum()
                            df.loc[outlier_mask, col] = median
                            logging.info(f"  {col}: 检测到 {n_replaced} 个离群值（Z-score > {outlier_std}），替换为中位数")

    # 新添加的时间特征（is_month_end 和 day_of_month）填充，若存在
    if 'is_month_end' in df.columns:
        df['is_month_end'] = df['is_month_end'].fillna(0).astype(int)
    if 'day_of_month' in df.columns:
        df['day_of_month'] = df['day_of_month'].fillna(15).astype(int)
    
    # 滞后特征缺失值填充
    lag_cols = [c for c in df.columns if c.startswith('T1_lag_') or c.startswith('T1_roll_')]
    if lag_cols:
        for col in lag_cols:
            if col in df.columns and df[col].dtype in [np.float64, np.float32]:
                df[col] = df[col].fillna(method='ffill')
                df[col] = df[col].fillna(df[col].median())

    # 3. 分类特征清洗
    categorical_cols = ['F7', 'F8']
    for col in categorical_cols:
        if col in df.columns:
            if df[col].isnull().sum() == len(df):
                logging.warning(f"  {col} 完全缺失，已跳过（不纳入特征）")
            else:
                # 记录缺失标记
                missing_mask = df[col].isnull()
                if missing_mask.sum() > 0:
                    df[f'{col}_missing'] = missing_mask.astype(int)
                # 用众数填充
                if not df[col].mode().empty:
                    fill_value = df[col].mode()[0]
                else:
                    fill_value = 'unknown'
                df[col] = df[col].astype(object).fillna(fill_value)

    # 4. 目标变量 T1 清洗
    if 'T1' in df.columns:
        df['T1'] = pd.to_numeric(df['T1'], errors='coerce')
        
        # 记录目标缺失
        t1_missing = df['T1'].isnull().sum()
        
        # 离群值处理
        if remove_outliers:
            valid_t1 = df['T1'].dropna()
            if len(valid_t1) > 0:
                mean = valid_t1.mean()
                std = valid_t1.std()
                if std > 0:
                    outlier_mask = np.abs((df['T1'] - mean) / std) > outlier_std
                    if outlier_mask.sum() > 0:
                        median = valid_t1.median()
                        df.loc[outlier_mask, 'T1'] = median
                        logging.info(f"  T1: 检测到 {outlier_mask.sum()} 个离群值，替换为中位数")
        
        # 缺失值填充（目标变量不添加缺失标记，直接填充）
        if imputation_method in ['forward_fill', 'forward_fill_knn']:
            df['T1'] = df['T1'].fillna(method='ffill')
        df['T1'] = df['T1'].fillna(df['T1'].median())

    logging.info(f"✅ 数据清洗完成：使用 {imputation_method} 处理缺失值，行数: {len(df)}")
    return df

# ------------------ 2. 特征提取 ------------------
def extract_features(df: pd.DataFrame, encoders: Optional[Dict[str, Dict]] = None) -> Tuple[pd.DataFrame, Optional[pd.Series], Dict[str, Dict]]:
    """
    从原始数据中提取用于建模的特征。
    返回 (X, y, encoders)；encoders 为字典映射，用于保持训练/推理一致性。
    
    注：若分类列完全缺失，会自动跳过（不纳入特征）
    """
    df = df.copy()

    # 提取日期相关特征
    df['dayofweek'] = df['F10'].dt.dayofweek  # 0=周一, 6=周日
    df['month'] = df['F10'].dt.month
    df['dayofyear'] = df['F10'].dt.dayofyear

    # 使用字典映射对离散型特征进行编码，保证训练与推理一致
    if encoders is None:
        encoders = {}

    # 对分类列编码（仅处理非完全缺失的列）
    encoded_cols = []
    for col in ['F7', 'F8']:
        if col in df.columns and df[col].notna().sum() > 0:  # 只处理非完全缺失
            df[col] = df[col].astype(object)
            if col in encoders and isinstance(encoders[col], dict):
                mapping = encoders[col]
            else:
                uniques = pd.Series(df[col].dropna().unique())
                mapping = {v: i for i, v in enumerate(uniques)}
                encoders[col] = mapping
            df[col + '_encoded'] = df[col].map(mapping).fillna(-1).astype(int)
            encoded_cols.append(col + '_encoded')

    # 定义最终用于模型的特征列（自动包含任何滞后/滚动特征：以 T1_lag_ 或 T1_roll_ 开头的列，以及 is_month_end/day_of_month）
    base_features = [
        'F1', 'F2', 'F3', 'F4', 'F5', 'F6', 'F9',
        'dayofweek', 'month', 'dayofyear',
        'is_month_end', 'day_of_month'
    ] + encoded_cols
    extra = [c for c in df.columns if re.match(r'^T1_lag_|^T1_roll_', c)]
    feature_cols = [c for c in base_features if c in df.columns] + extra
    X = df[feature_cols]
    y = df.get('T1', None)

    return X, y, encoders

# ------------------ 3. 模型训练 ------------------


def train_model(X_train, y_train, random_state: int = 42):
    """
    训练一个随机森林回归模型
    """
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=random_state,
        n_jobs=-1,  # 使用所有CPU核心
        max_depth=10,  # 限制深度，防止过拟合
        min_samples_split=5
    )
    model.fit(X_train, y_train)
    return model


def get_model_by_name(name: str, random_state: int = 42, params: dict = None):
    name = name.lower()
    if params is None:
        params = {}
    if name == 'rf':
        m = RandomForestRegressor(random_state=random_state, n_jobs=-1, **params)
    elif name == 'hgb':
        try:
            from sklearn.ensemble import HistGradientBoostingRegressor
            m = HistGradientBoostingRegressor(random_state=random_state, **params)
        except Exception:
            logging.error('HistGradientBoostingRegressor not available in this environment.')
            m = RandomForestRegressor(random_state=random_state, n_jobs=-1, **params)
    elif name == 'lgb' and lgb is not None:
        m = lgb.LGBMRegressor(random_state=random_state, n_jobs=-1, **params)
    elif name == 'xgb' and xgb is not None:
        m = xgb.XGBRegressor(random_state=random_state, n_jobs=-1, **params)
    else:
        logging.warning(f"Model {name} not available; falling back to RandomForest")
        m = RandomForestRegressor(random_state=random_state, n_jobs=-1, **params)
    return m

# ------------------ 3.5 时间序列交叉验证评估 ------------------
def evaluate_with_time_series_cv(X, y, n_splits=4, random_state: Optional[int] = 42):
    """
    使用时间序列交叉验证评估模型性能
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    maes, rmses = [], []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
        y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]

        # 训练临时模型
        # 使用默认的随机森林作为基线；若需要可以替换为其他模型
        model = get_model_by_name('rf', random_state=random_state)
        model.fit(X_train_fold, y_train_fold)

        # 预测并评估
        preds = model.predict(X_val_fold)
        mae = mean_absolute_error(y_val_fold, preds)
        rmse = np.sqrt(mean_squared_error(y_val_fold, preds))
        maes.append(mae)
        rmses.append(rmse)
        logging.info(f"   Fold {fold+1}: MAE={mae:.2f}, RMSE={rmse:.2f}")

    avg_mae = np.mean(maes)
    avg_rmse = np.mean(rmses)
    std_mae = np.std(maes)
    std_rmse = np.std(rmses)

    logging.info(f"🔍 时间序列交叉验证结果（{n_splits}折）:")
    logging.info(f"   平均 MAE: {avg_mae:.2f} ± {std_mae:.2f}")
    logging.info(f"   平均 RMSE: {avg_rmse:.2f} ± {std_rmse:.2f}")
    return avg_mae, avg_rmse

# ------------------ 4. 模型评估 ------------------
def evaluate_model(model, X_val, y_val):
    """
    评估模型性能，返回预测值和评估指标
    """
    preds = model.predict(X_val)
    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))
    logging.info("✅ 模型评估结果:")
    logging.info(f"   MAE: {mae:.2f}")
    logging.info(f"   RMSE: {rmse:.2f}")
    return preds, mae, rmse


def time_series_validate(df: pd.DataFrame, n_splits: int = 5, visualize: bool = False, out_dir: str = 'cv_plots', imputation_method: str = 'forward_fill_knn') -> Dict[str, float]:
    """基于时间序列的交叉验证（TimeSeriesSplit），返回平均 MAE 和 RMSE。

    注意：残差图生成功能已禁用，`visualize` 参数将被忽略。
    """
    if 'T1' not in df.columns:
        logging.error('数据不包含目标列 T1，无法做时间序列验证。')
        return {}

    df_sorted = df.sort_values('F10').reset_index(drop=True)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    maes = []
    rmses = []
    residual_stats = []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(df_sorted), start=1):
        train_fold = df_sorted.loc[train_idx].reset_index(drop=True)
        test_fold = df_sorted.loc[df_sorted.index.isin(test_idx)].reset_index(drop=True)

        # 清洗并提取特征（保持每折独立）
        train_clean = clean_data(train_fold, imputation_method=imputation_method)
        train_clean = create_lag_features(train_clean)
        X_tr, y_tr, encoders = extract_features(train_clean)

        test_clean = clean_data(test_fold, imputation_method=imputation_method)
        test_clean = create_lag_features(test_clean)
        X_te, y_te, _ = extract_features(test_clean, encoders=encoders)

        model = train_model(X_tr, y_tr)
        preds = model.predict(X_te)

        mae = mean_absolute_error(y_te, preds)
        rmse = np.sqrt(mean_squared_error(y_te, preds))
        logging.info(f'Fold {fold}: MAE={mae:.3f}, RMSE={rmse:.3f}')
        maes.append(mae)
        rmses.append(rmse)

        # 分析残差统计
        res_stats = analyze_fold_residuals(test_clean['F10'], y_te.reset_index(drop=True), pd.Series(preds), fold_idx=fold)
        residual_stats.append(res_stats)
        logging.info(f"  残差分析: 均值={res_stats['mean']:.2f}, 标准差={res_stats['std']:.2f}, 最大误差={res_stats['max_abs']:.2f} (日期: {res_stats.get('max_date', 'N/A')}), 异常点={res_stats['n_anomalies']}")

        # 残差图已禁用（保留参数以保持 CLI 兼容）

    results = {
        'mae_mean': float(np.mean(maes)) if maes else None,
        'rmse_mean': float(np.mean(rmses)) if rmses else None,
        'folds': len(maes),
        'residual_stats': residual_stats
    }
    logging.info(f"TimeSeries CV results: MAE={results['mae_mean']:.3f}, RMSE={results['rmse_mean']:.3f} over {results['folds']} folds")
    return results



def create_lag_features(df: pd.DataFrame, target: str = 'T1', lags: range = range(1, 8), windows: list = [7, 14, 30]) -> pd.DataFrame:
    """为时间序列添加滞后、滚动均值及月底特征。返回含新列的 DataFrame。"""
    df = df.copy()
    if 'F10' not in df.columns:
        return df
    df = df.sort_values('F10').reset_index(drop=True)
    
    # 添加 is_month_end 标记（捕捉月底效应）
    df['is_month_end'] = df['F10'].dt.is_month_end.astype(int)
    df['day_of_month'] = df['F10'].dt.day
    
    if target not in df.columns:
        return df
    
    # 标准滞后特征（1-7 天）
    for l in lags:
        df[f'{target}_lag_{l}'] = df[target].shift(l)
    
    # 扩展滞后特征（7、14、30 天）
    for lag_day in [7, 14, 30]:
        df[f'{target}_lag_{lag_day}d'] = df[target].shift(lag_day)
    
    # 滚动均值窗口
    for w in windows:
        df[f'{target}_roll_{w}'] = df[target].shift(1).rolling(window=w, min_periods=1).mean()
    
    return df


def select_features_via_importance(X: pd.DataFrame, y: pd.Series, top_k: Optional[int] = None):
    """用随机森林基于重要性选择特征，返回保留的特征列表。"""
    rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X.fillna(0), y)
    importances = pd.Series(rf.feature_importances_, index=X.columns)
    if top_k:
        selected = importances.nlargest(top_k).index.tolist()
    else:
        thresh = importances.median()
        selected = importances[importances >= thresh].index.tolist()
    logging.info(f"特征选择保留 {len(selected)} 个特征: {selected}")
    return selected


## 残差图功能已移除


def analyze_fold_residuals(dates, y_true, preds, fold_idx: int = 1) -> Dict[str, float]:
    """
    分析单个折的残差，返回统计信息（均值、标准差、最大误差日期等）
    """
    res = y_true - preds
    abs_res = np.abs(res)
    
    stats = {
        'fold': fold_idx,
        'mean': float(np.mean(res)),
        'std': float(np.std(res)),
        'max_abs': float(np.max(abs_res)),
        'max_idx': int(np.argmax(abs_res)),
        'max_val': float(res.iloc[np.argmax(abs_res)]),
        'n_anomalies': int((abs_res > np.mean(abs_res) + 2*np.std(abs_res)).sum())
    }
    
    # 检测最大误差对应的日期（如果可用）
    if len(dates) > stats['max_idx']:
        try:
            max_date = dates.iloc[stats['max_idx']]
            stats['max_date'] = str(max_date)
        except:
            stats['max_date'] = 'N/A'
    
    return stats


def tune_model(X: pd.DataFrame, y: pd.Series, n_iter: int = 10, n_splits: int = 5, random_state: int = 42, model_name: str = 'rf'):
    """使用 TimeSeriesSplit + RandomizedSearchCV 调参，返回最佳模型与参数。"""
    model_name = model_name.lower()
    tscv = TimeSeriesSplit(n_splits=n_splits)
    
    if model_name == 'rf':
        param_dist = {
            'n_estimators': [100, 200, 300],
            'max_depth': [5, 8, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'max_features': ['sqrt', 'log2', 0.5]
        }
        base = RandomForestRegressor(random_state=random_state, n_jobs=-1)
    elif model_name == 'lightgbm':
        param_dist = {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7, 10],
            'num_leaves': [20, 31, 50, 100]
        }
        base = lgb.LGBMRegressor(random_state=random_state, verbose=-1, n_jobs=-1) if lgb else RandomForestRegressor(random_state=random_state, n_jobs=-1)
    elif model_name == 'xgboost':
        param_dist = {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.01, 0.05, 0.1],
            'max_depth': [3, 5, 7, 10],
            'colsample_bytree': [0.5, 0.7, 1.0]
        }
        base = xgb.XGBRegressor(random_state=random_state, n_jobs=-1, verbosity=0) if xgb else RandomForestRegressor(random_state=random_state, n_jobs=-1)
    else:
        param_dist = {'max_depth': [5, 10, 15]}
        base = RandomForestRegressor(random_state=random_state, n_jobs=-1)
    
    logging.info(f"🔧 开始对 {model_name.upper()} 调参（{n_iter} 次迭代）...")
    rs = RandomizedSearchCV(base, param_distributions=param_dist, n_iter=n_iter, cv=tscv,
                            scoring='neg_mean_absolute_error', random_state=random_state, n_jobs=-1, error_score='raise')
    try:
        rs.fit(X, y)
        logging.info(f"🔧 {model_name.upper()} 调参完成，最佳参数: {rs.best_params_}")
        return rs.best_estimator_, rs.best_params_
    except Exception as e:
        logging.error(f"调参过程中出错 ({model_name}): {e}")
        return None, None


def tune_multiple_models(X: pd.DataFrame, y: pd.Series, n_iter: int = 10, n_splits: int = 5, random_state: int = 42, models: list = None, save: bool = True):
    """对多个模型进行调参并比较，返回每个模型的最佳参数与性能。

    参数:
    - save: 是否保存调参后的最佳模型到磁盘。
    """
    if models is None:
        models = ['rf']
    
    results = {}
    for model_name in models:
        best_model, best_params = tune_model(X, y, n_iter=n_iter, n_splits=n_splits, random_state=random_state, model_name=model_name)
        if best_model is not None:
            avg_mae, avg_rmse = evaluate_with_time_series_cv(X, y, n_splits=5, random_state=random_state)
            results[model_name] = {
                'model': best_model,
                'params': best_params,
                'mae': avg_mae,
                'rmse': avg_rmse
            }
            if save:
                joblib.dump(best_model, f"sales_model_{model_name}_tuned.pkl")
                logging.info(f"✅ 已保存 {model_name.upper()} 模型为 sales_model_{model_name}_tuned.pkl")
            else:
                logging.info(f"⚠️ 已禁用保存（--no-save），跳过持久化 {model_name.upper()} 调参模型。")
    
    if results:
        logging.info("\n" + "="*60)
        logging.info("📊 多模型调参对比结果：")
        logging.info("="*60)
        for model_name, res in sorted(results.items(), key=lambda x: x[1]['mae']):
            logging.info(f"{model_name.upper():12} | MAE={res['mae']:8.2f} | RMSE={res['rmse']:8.2f}")
        logging.info("="*60 + "\n")
    
    return results

# ------------------ 主流程 ------------------
def main():
    parser = argparse.ArgumentParser(description="Train sales forecast model from Excel data")
    parser.add_argument('--train', default=None, help='训练文件路径，支持 xlsx/xlsm（优先使用指定路径，否则查找 train.xlsm 或 train.xlsx）')
    parser.add_argument('--val', default=None, help='可选的验证文件路径（优先使用指定路径，否则查找 val.xlsm 或 val.xlsx）')
    parser.add_argument('--repeat', type=int, default=1, help='重复训练/评估次数，便于统计稳定性')
    parser.add_argument('--base-seed', type=int, default=None, help='基准随机种子；若未指定则使用随机种子')
    parser.add_argument('--tune', action='store_true', help='是否在训练前使用随机搜索调参')
    parser.add_argument('--n-iter', type=int, default=10, help='调参时 RandomizedSearchCV 的迭代次数')
    parser.add_argument('--select-features', action='store_true', help='是否进行基于重要性的特征选择')
    parser.add_argument('--top-k', type=int, default=None, help='如果使用特征选择，保留前 K 个特征（默认按重要性中位数阈值）')
    parser.add_argument('--visualize', action='store_true', help='残差图功能已禁用（参数保留以兼容旧命令）')
    parser.add_argument('--models', default='rf', help='要比较的模型列表，用逗号分隔（rf, lightgbm, xgboost, hgb），默认为 rf')
    parser.add_argument('--no-save', action='store_true', help='不保存任何模型/特征/预测等产物，仅在内存中评估')
    parser.add_argument('--imputation', choices=['median', 'forward_fill', 'knn', 'forward_fill_knn'], 
                        default='forward_fill_knn', help='缺失值处理方法（默认推荐：forward_fill_knn）')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

    train_file = args.train
    logging.info("🚀 开始加载训练数据...")
    if not train_file:
        for candidate in ('train.xlsm', 'train.xlsx'):
            if os.path.exists(candidate):
                train_file = candidate
                break

    if not train_file or not os.path.exists(train_file):
        logging.error(f"训练文件未找到: {train_file}")
        return

    # 让 pandas 自动使用 openpyxl 引擎对 xlsx/xlsm 进行读取
    train_df = pd.read_excel(train_file, engine='openpyxl')
    logging.info(f"加载成功，数据形状: {train_df.shape}")

    logging.info("🧹 正在清洗数据...")
    train_df_cleaned = clean_data(train_df, imputation_method=args.imputation)
    # 增加滞后/滚动特征
    train_df_cleaned = create_lag_features(train_df_cleaned)
    logging.info("数据清洗完成。")

    logging.info("📈 正在提取特征...")
    X_train, y_train, encoders = extract_features(train_df_cleaned)
    logging.info(f"特征提取完成，特征维度: {X_train.shape}")

    # 可选：基于特征重要性进行特征选择
    if args.select_features:
        selected = select_features_via_importance(X_train, y_train, top_k=args.top_k)
        if not selected:
            logging.warning('特征选择未选择到任何特征，跳过特征选择。')
        else:
            X_train = X_train[selected]
            if not args.no_save:
                joblib.dump(selected, 'selected_features.pkl')
                logging.info(f'已保存所选特征列表到 selected_features.pkl，数量: {len(selected)}')
            else:
                logging.info('⚠️ 已启用 --no-save，跳过保存所选特征列表。')

    logging.info("🧠 正在训练模型...")
    model = train_model(X_train, y_train)
    if not args.no_save:
        joblib.dump(model, "sales_model.pkl")
        joblib.dump(encoders, "encoders.pkl")
        logging.info("✅ 模型训练完成，已保存为 sales_model.pkl 和 encoders.pkl")
    else:
        logging.info("⚠️ 已启用 --no-save，跳过保存模型与编码器。")


    # 根据 repeat/base-seed 决定是否重复训练并统计 CV 指标
    repeat = args.repeat
    base_seed = args.base_seed
    logging.info("🔍 正在使用时间序列交叉验证评估模型泛化能力...")

    cv_maes = []
    cv_rmses = []
    seeds = []
    if repeat <= 0:
        repeat = 1

    if base_seed is not None:
        seeds = [base_seed + i for i in range(repeat)]
    else:
        seeds = [random.randrange(1_000_000) for _ in range(repeat)]

    for i, s in enumerate(seeds, start=1):
        logging.info(f"Run {i}/{repeat} with seed={s}...")
        np.random.seed(s)
        random.seed(s)
        # 如果用户要求调参，则在第一次循环做调参并使用最佳模型参数训练
        if args.tune and i == 1:
            logging.info("🔧 开始多模型调参比较...")
            model_list = [m.strip() for m in args.models.split(',')]
            tune_multiple_models(X_train, y_train, n_iter=args.n_iter, n_splits=5, random_state=s, models=model_list, save=not args.no_save)
            # 评估基础 RF 模型
            avg_mae, avg_rmse = evaluate_with_time_series_cv(X_train, y_train, n_splits=5, random_state=s)
        else:
            avg_mae, avg_rmse = evaluate_with_time_series_cv(X_train, y_train, n_splits=5, random_state=s)
        cv_maes.append(avg_mae)
        cv_rmses.append(avg_rmse)

    cv_mae = float(np.mean(cv_maes))
    cv_rmse = float(np.mean(cv_rmses))
    if repeat > 1:
        logging.info(f"🔁 重复训练 {repeat} 次后 CV 指标平均: MAE={cv_mae:.3f}, RMSE={cv_rmse:.3f} (seeds={seeds})")

    val_file = args.val
    # 若未指定验证文件，则优先查找 val.xlsm，再查找 val.xlsx
    if not val_file:
        for candidate in ('val.xlsm', 'val.xlsx'):
            if os.path.exists(candidate):
                val_file = candidate
                break

    if val_file and os.path.exists(val_file):
        logging.info("--- 面试环节：加载验证集并进行预测 ---")
        val_df = pd.read_excel(val_file, engine='openpyxl')
        logging.info(f"加载验证集成功，数据形状: {val_df.shape}")

        val_df_cleaned = clean_data(val_df, imputation_method=args.imputation)
        X_val, _, _ = extract_features(val_df_cleaned, encoders=encoders)

        if args.no_save:
            pred_model = model
        else:
            pred_model = joblib.load("sales_model.pkl")
        logging.info("正在进行预测...")
        future_preds = pred_model.predict(X_val)

        result_df = val_df_cleaned.copy()
        result_df['Predicted_T1'] = np.round(future_preds).astype(int)

        if not args.no_save:
            output_file = "future_week_prediction.xlsx"
            result_df.to_excel(output_file, index=False)
            logging.info(f"✅ 预测结果已保存至 {output_file}")
        else:
            logging.info("⚠️ 已启用 --no-save，跳过保存预测结果文件。")

        if 'T1' in val_df_cleaned.columns:
            logging.info("正在评估模型在验证集上的表现...")
            y_val = val_df_cleaned['T1']
            _, mae, rmse = evaluate_model(loaded_model, X_val, y_val)
        else:
            logging.info("注意：验证集未提供真实T1标签，无法计算评估指标。")
    else:
        logging.info("未找到验证集文件 (val.xlsm 或 val.xlsx)，改用时间序列交叉验证评估模型。")
        # 在没有外部验证集的情况下使用时间序列交叉验证
        ts_results = time_series_validate(train_df_cleaned, n_splits=5, visualize=args.visualize, out_dir='cv_plots')
        logging.info(f"时间序列交叉验证结果: {ts_results}")

    logging.info("🎉 所有任务执行完毕！")


if __name__ == '__main__':
    main()
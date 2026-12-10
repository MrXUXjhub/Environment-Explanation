"""XGBoost：独立的模型训练、交叉验证与精度评价脚本。"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. 数据路径、响应变量和预测变量
ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / 'data/GE.csv'
TARGETS = ['SGE', 'EGE', 'GiniStart', 'GiniEnd']
FEATURES = ['Day of Week', 'Hour of Day', 'O3', 'PM2.5', 'PM10', 'SO2',
            'NO2', 'CO', 'Temperature', 'Wind Speed', 'Pressure',
            'Humidity', 'Precipitation']
WINDOW, N_SPLITS = 24, 5
SAVE_PLOTS = True
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                     'pdf.fonttype': 42, 'svg.fonttype': 'none'})

from xgboost import XGBRegressor

# 2. 模型与参数网格
MODEL_NAME = 'XGBoost'
OUTPUT_DIR = ROOT / 'results/XGBoost'
MODEL = XGBRegressor(booster='gbtree', objective='reg:squarederror', max_leaves=127,
                     seed=42, n_jobs=2, colsample_bytree=.6, subsample=.7, eval_metric='rmse')
PARAM_GRID = {'n_estimators': [600, 800, 1000], 'max_depth': [3], 'learning_rate': [.02]}


def metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {'MAE': float(mean_absolute_error(actual, predicted)),
            'RMSE': float(np.sqrt(mse)), 'MSE': float(mse),
            'R2': float(r2_score(actual, predicted))}


def plot_predictions(predictions):
    """One figure per model, with shared axis labels and one legend."""
    cols = min(2, len(TARGETS)); rows = (len(TARGETS) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(7.2, 3.3 * rows + 0.4), squeeze=False)
    fig.subplots_adjust(left=.12, right=.98, bottom=.12, top=.88, wspace=.32, hspace=.38)
    used = []
    for ax, target in zip(axes.flat, TARGETS):
        used.append(ax)
        table = predictions[predictions.target == target]
        for split, color, label in [('train', '#287FA3', 'Train'), ('test', '#D34A4A', 'Test')]:
            subset = table[table.split == split]
            ax.scatter(subset.actual, subset.predicted, s=12, alpha=.7, color=color, label=label)
        low = min(table.actual.min(), table.predicted.min())
        high = max(table.actual.max(), table.predicted.max())
        pad = max((high-low)*.05, 1e-6)
        ax.plot([low-pad, high+pad], [low-pad, high+pad], 'k--', lw=1, label='y = x')
        ax.set(xlim=(low-pad, high+pad), ylim=(low-pad, high+pad), title=target)
        ax.grid(alpha=.2)
    for ax in axes.flat[len(TARGETS):]:
        fig.delaxes(ax)
    handles, labels = used[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.55, .98), ncol=3, frameon=False)
    fig.supxlabel('Actual Values', fontsize=13)
    fig.supylabel('Predicted Values', fontsize=13)
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(OUTPUT_DIR / f'predictions.{extension}', dpi=600)
    plt.close(fig)


def main():
    # 3. 直接读取 CSV，并按 date + Hour of Day 排序
    data = pd.read_csv(DATA_FILE)
    data['timestamp'] = (pd.to_datetime(data['date']).dt.normalize()
                         + pd.to_timedelta(data['Hour of Day'], unit='h'))
    data = data.sort_values('timestamp', kind='stable').reset_index(drop=True)
    X = data[FEATURES].to_numpy(float)

    # 六个模型使用同一批目标时刻；跨越缺失小时的窗口不参与分析
    continuous = data['timestamp'].diff().eq(pd.Timedelta(hours=1))
    ids = np.flatnonzero(continuous.rolling(WINDOW - 1).sum().eq(WINDOW - 1))
    cut = int(len(data) * 0.8)
    train_ids, test_ids = ids[ids < cut], ids[ids >= cut]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_metrics, all_predictions = [], []

    # 4. 仅在训练期进行五折扩展窗口交叉验证
    cv = TimeSeriesSplit(n_splits=N_SPLITS)
    for target in TARGETS:
        y = data[target].to_numpy(float)
        search = GridSearchCV(MODEL, PARAM_GRID, scoring='neg_mean_squared_error',
                              cv=cv, n_jobs=1)
        search.fit(X[train_ids], y[train_ids])
        model = search.best_estimator_
        cv_rmse = float(np.sqrt(-search.best_score_))
        print(target, 'best parameters:', search.best_params_)
        pd.DataFrame(search.cv_results_).to_csv(OUTPUT_DIR / f'{target}_cv.csv', index=False)

        # 5. 评价并保存模型，供 SHAP_PDP.py 直接读取
        for split, ids in [('train', train_ids), ('test', test_ids)]:
            predicted = model.predict(X[ids]).astype(float)
            score = {'target': target, 'model': MODEL_NAME, 'split': split,
                     'n': len(ids), **metrics(y[ids], predicted), 'CV_RMSE': cv_rmse}
            all_metrics.append(score)
            all_predictions.append(pd.DataFrame({'target': target, 'split': split,
                'source_row': ids, 'timestamp': data['timestamp'].iloc[ids].to_numpy(),
                'actual': y[ids], 'predicted': predicted}))
            print(target, split, score)
        joblib.dump({'model': model, 'model_name': MODEL_NAME, 'target': target,
                     'features': FEATURES, 'X_train': X[train_ids]},
                    OUTPUT_DIR / f'{target}_model.joblib')

    predictions = pd.concat(all_predictions, ignore_index=True)
    pd.DataFrame(all_metrics).to_csv(OUTPUT_DIR / 'metrics.csv', index=False)
    predictions.to_csv(OUTPUT_DIR / 'predictions.csv', index=False)
    if SAVE_PLOTS:
        plot_predictions(predictions)


if __name__ == '__main__':
    main()

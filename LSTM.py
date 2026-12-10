"""LSTM：24小时输入窗口，缩放器仅使用训练数据拟合。"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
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

import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

# 2. 模型参数
MODEL_NAME = 'LSTM'
OUTPUT_DIR = ROOT / 'results/LSTM'
UNITS, DROPOUT, LEARNING_RATE = 128, 0.3, 0.01
EPOCHS, BATCH_SIZE, SEED = 50, 32, 5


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


def fit_lstm(X, y, train_ids, evaluate_ids):
    """每一折只在训练数据上拟合缩放器，再构造 24×13 输入窗口。"""
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    rows = np.unique(np.concatenate([np.arange(i-WINDOW+1, i+1) for i in train_ids]))
    sx = MinMaxScaler().fit(X[rows])
    sy = MinMaxScaler().fit(y[train_ids, None])
    scaled_X = sx.transform(X).astype(np.float32)
    train_X = np.stack([scaled_X[i-WINDOW+1:i+1] for i in train_ids])
    evaluate_X = np.stack([scaled_X[i-WINDOW+1:i+1] for i in evaluate_ids])
    train_y = sy.transform(y[train_ids, None]).astype(np.float32)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(WINDOW, len(FEATURES))),
        tf.keras.layers.LSTM(UNITS, activation='tanh'),
        tf.keras.layers.Dropout(DROPOUT),
        tf.keras.layers.Dense(1)])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE), loss='mse')
    model.fit(train_X, train_y, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)
    train_prediction = sy.inverse_transform(model(train_X, training=False).numpy()).ravel().astype(float)
    prediction = sy.inverse_transform(model(evaluate_X, training=False).numpy()).ravel().astype(float)
    return model, sx, sy, train_prediction, prediction


def main():
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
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

    # 4. 固定原始参数，在训练期进行五折扩展窗口验证
    for target in TARGETS:
        y = data[target].to_numpy(float)
        cv_scores = []
        for fold, (a, b) in enumerate(TimeSeriesSplit(n_splits=N_SPLITS).split(train_ids), 1):
            _, _, _, _, prediction = fit_lstm(X, y, train_ids[a], train_ids[b])
            cv_scores.append({'fold': fold, **metrics(y[train_ids[b]], prediction)})
        pd.DataFrame(cv_scores).to_csv(OUTPUT_DIR / f'{target}_cv.csv', index=False)
        cv_rmse = float(np.sqrt(np.mean([score['MSE'] for score in cv_scores])))

        # 5. 用全部训练数据拟合；测试期不参与缩放或早停
        model, sx, sy, train_prediction, test_prediction = fit_lstm(X, y, train_ids, test_ids)
        model.save(OUTPUT_DIR / f'{target}_model.keras')
        joblib.dump({'scaler_X': sx, 'scaler_y': sy, 'features': FEATURES,
                     'target': target, 'window': WINDOW},
                    OUTPUT_DIR / f'{target}_scalers.joblib')
        for split, ids, predicted in [('train', train_ids, train_prediction),
                                      ('test', test_ids, test_prediction)]:
            score = {'target': target, 'model': MODEL_NAME, 'split': split,
                     'n': len(ids), **metrics(y[ids], predicted), 'CV_RMSE': cv_rmse}
            all_metrics.append(score)
            all_predictions.append(pd.DataFrame({'target': target, 'split': split,
                'source_row': ids, 'timestamp': data['timestamp'].iloc[ids].to_numpy(),
                'actual': y[ids], 'predicted': predicted}))
            print(target, split, score)

    predictions = pd.concat(all_predictions, ignore_index=True)
    pd.DataFrame(all_metrics).to_csv(OUTPUT_DIR / 'metrics.csv', index=False)
    predictions.to_csv(OUTPUT_DIR / 'predictions.csv', index=False)
    if SAVE_PLOTS:
        plot_predictions(predictions)


if __name__ == '__main__':
    main()

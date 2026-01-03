import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# ==========================================
# 1. 加载数据 (读取 monitor.py 生成的 CSV)
# ==========================================
def load_and_preprocess():
    try:
        df = pd.read_csv('sensor_data.csv')
        # 转换时间格式
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        df.set_index('Timestamp', inplace=True)
    except FileNotFoundError:
        print("错误: 未找到 sensor_data.csv。请先运行 monitor.py 采集一些数据。")
        return None

    # ==========================================
    # 2. 数据去噪 (Denoising - Moving Average)
    # ==========================================
    # 使用 3 个窗口的移动平均法去除传感器抖动 [cite: 33]
    df['Hum_Smooth'] = df['Soil_Moisture(%)'].rolling(window=3).mean().fillna(method='bfill')
    df['Temp_Smooth'] = df['Temperature(C)'].rolling(window=3).mean().fillna(method='bfill')

    # ==========================================
    # 3. 归一化 (Normalization [0, 1])
    # ==========================================
    # 将数据缩放到 0 到 1 之间 [cite: 34]
    scaler = MinMaxScaler()
    df[['Hum_Norm', 'Temp_Norm']] = scaler.fit_transform(df[['Hum_Smooth', 'Temp_Smooth']])
    
    return df, scaler

# ==========================================
# 4. 绘图：展示去噪效果 (对应 image_cf62d2.png)
# ==========================================
def plot_denoising(df):
    plt.figure(figsize=(12, 5))
    
    # 湿度去噪对比
    plt.subplot(1, 2, 1)
    plt.plot(df.index, df['Soil_Moisture(%)'], alpha=0.4, label='Raw Data')
    plt.plot(df.index, df['Hum_Smooth'], color='red', label='Denoised (Moving Avg)')
    plt.title('Soil Humidity Trends')
    plt.legend()

    # 温度去噪对比
    plt.subplot(1, 2, 2)
    plt.plot(df.index, df['Temperature(C)'], alpha=0.4, label='Raw Data')
    plt.plot(df.index, df['Temp_Smooth'], color='orange', label='Denoised')
    plt.title('Temperature Trends')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('denoising_results.png') # 保存图1
    print("图1已生成: denoising_results.png")
    plt.show()

# ==========================================
# 5. 建模与预测 (Linear Regression & LSTM)
# ==========================================
def build_and_predict(df, scaler):
    # 准备线性回归数据 (预测趋势) [cite: 39]
    X_lin = np.arange(len(df)).reshape(-1, 1)
    y_lin = df['Hum_Smooth'].values
    lin_model = LinearRegression().fit(X_lin, y_lin)
    lin_pred = lin_model.predict(X_lin)

    # 准备 LSTM 数据 (时间序列预测) [cite: 40]
    data = df['Hum_Norm'].values.reshape(-1, 1)
    look_back = 3
    
    def create_dataset(dataset):
        X, Y = [], []
        for i in range(len(dataset)-look_back-1):
            X.append(dataset[i:(i+look_back), 0])
            Y.append(dataset[i + look_back, 0])
        return np.array(X), np.array(Y)

    X_lstm, y_lstm = create_dataset(data)
    X_lstm = np.reshape(X_lstm, (X_lstm.shape[0], 1, X_lstm.shape[1]))

    # 构建轻量级 LSTM
    model = Sequential([
        LSTM(10, input_shape=(1, look_back)),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_lstm, y_lstm, epochs=20, verbose=0)

    # 预测并逆归一化
    lstm_pred = model.predict(X_lstm)
    # 为了逆转归一化，我们需要补齐维度
    dummy = np.zeros((len(lstm_pred), 2))
    dummy[:, 0] = lstm_pred.flatten()
    lstm_pred_final = scaler.inverse_transform(dummy)[:, 0]

    # ==========================================
    # 6. 绘图：预测对比 (对应 image_cf62f2.png)
    # ==========================================
    plt.figure(figsize=(10, 6))
    plt.plot(df.index, df['Hum_Smooth'], label='Actual Data (Denoised)', color='blue')
    plt.plot(df.index, lin_pred, '--', label='Linear Regression Trend', color='green')
    
    # 对齐 LSTM 的时间轴进行绘制
    plt.plot(df.index[look_back+1:], lstm_pred_final, 'r.-', label='LSTM Prediction')
    
    plt.title('Humidity Prediction: Linear Regression vs LSTM')
    plt.legend()
    plt.savefig('prediction_comparison.png') # 保存图2
    print("图2已生成: prediction_comparison.png")
    plt.show()

if __name__ == "__main__":
    data_df, data_scaler = load_and_preprocess()
    if data_df is not None:
        plot_denoising(data_df)
        build_and_predict(data_df, data_scaler)
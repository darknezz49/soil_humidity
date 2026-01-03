import time
import csv
import os
import random
import datetime

# =================配置=================
# DEMO_MODE = True: 生成模拟数据（录视频、无硬件时使用）
# DEMO_MODE = False: 从树莓派真实引脚读取数据
DEMO_MODE = True 

# 数据采集间隔（秒）。作业要求30分钟(1800s)，拍视频建议改小，如2s。
INTERVAL = 2 if DEMO_MODE else 1800 
FILENAME = "sensor_data.csv"

def read_sensors():
    if DEMO_MODE:
        temp = round(random.uniform(22.0, 28.0), 1)
        soil_moisture = round(random.uniform(30.0, 60.0), 1) 
        air_humidity = round(random.uniform(40.0, 50.0), 1)
        return temp, air_humidity, soil_moisture
    else:
        # 这里预留真实硬件接口逻辑
        return 25.0, 45.0, 50.0 

def save_to_csv(timestamp, temp, air_hum, soil_hum):
    file_exists = os.path.isfile(FILENAME)
    with open(FILENAME, mode='a', newline='') as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["Timestamp", "Temperature(C)", "Air_Humidity(%)", "Soil_Moisture(%)"])
        writer.writerow([timestamp, temp, air_hum, soil_hum])

def main():
    print("--- Raspberry Pi Plant Monitor Started ---")
    try:
        while True:
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            temp, air_hum, soil_hum = read_sensors()
            print(f"[{timestamp}] Temp: {temp}C | Air Hum: {air_hum}% | Soil: {soil_hum}% - Saved.")
            save_to_csv(timestamp, temp, air_hum, soil_hum)
            time.sleep(INTERVAL)
    except KeyboardInterrupt:
        print("\nMonitoring Stopped.")

if __name__ == "__main__":
    main()
from typing import List

import numpy as np
import pandas
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from dtaidistance import dtw



def visualize(data: List[pandas.DataFrame], x_column: str, y_column: str, file_path: str) -> None:
    # fig = plt.figure('Coordinate curve')
    fig, axis = plt.subplots(len(data), 1)
    for idx, d in enumerate(data):
        axis[idx].plot(d[x_column], d[y_column], '-r', linewidth=3)
        axis[idx].set_title("Calculated data")
    plt.savefig(file_path)
    plt.close()



# Параметры фильтров
def butter_bandpass(lowcut, highcut, fs, order=5):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return b, a

def butter_lowpass(cutoff, fs, order=5):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

def apply_bandpass_filter(data, lowcut, highcut, fs, order=5):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = filtfilt(b, a, data)
    return y

def apply_lowpass_filter(data, cutoff, fs, order=5):
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = filtfilt(b, a, data)
    return y

# Параметры системы
fs = 20  # Частота дискретизации (Гц)
sma_window = 40  # Окно для SMA
threshold = 0.2  # Порог для SMA ωz
min_duration = 2.5 * fs  # Минимальная длина события
max_duration = 15 * fs  # Максимальная длина события

# Генерация данных (пример)
np.random.seed(42)
time = np.linspace(0, 30, 30 * fs)  # 30 секунд
ax = np.sin(time) + 0.1 * np.random.randn(len(time))  # Пример данных акселерометра
wz = np.sin(time) + 0.1 * np.random.randn(len(time))  # Пример данных гироскопа

# Применение фильтров
ax_filtered = apply_bandpass_filter(ax, 0.1, 5, fs)
wz_filtered = apply_lowpass_filter(wz, 5, fs)

# Определение начала и конца манёвров с использованием SMA
sma_wz = np.convolve(wz_filtered, np.ones(sma_window) / sma_window, mode='same')

# Детектирование событий
events = []
start = None
for i in range(len(sma_wz)):
    if sma_wz[i] > threshold and start is None:
        start = i
    elif sma_wz[i] < threshold and start is not None:
        end = i
        event_duration = end - start
        if min_duration <= event_duration <= max_duration:
            events.append((start, end))
        start = None

# Сохранение данных ax

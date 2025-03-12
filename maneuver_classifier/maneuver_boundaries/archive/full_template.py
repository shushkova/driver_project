import numpy as np
from scipy.signal import butter, lfilter
import pandas as pd
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean


# Фильтр низких частот для данных гироскопа
def lowpass_filter(data, cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low')
    y = lfilter(b, a, data)
    return y


# Фильтр полосы для данных акселерометра
def bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    y = lfilter(b, a, data)
    return y


# Простое скользящее среднее (SMA)
def calculate_sma(data, window_size):
    return np.convolve(data, np.ones(window_size) / window_size, mode='valid')


# Алгоритм обнаружения манёвров
def detect_maneuvers(ωz, ax, threshold_ωz, fs, min_duration=2.5, max_duration=15):
    sma_ωz = calculate_sma(ωz, 40)  # скользящее среднее на 40 выборках (~2 секунды при частоте 20 Гц)
    events = []
    i = 0
    while i < len(sma_ωz):
        if sma_ωz[i] > threshold_ωz:  # Если скользящее среднее выше порога, то событие начинается
            start = max(0, i - 40)
            while i < len(sma_ωz) and sma_ωz[i] > threshold_ωz:
                i += 1
            end = min(len(ωz), i + 40)
            event_duration = (end - start) / fs  # Длительность события в секундах
            if min_duration <= event_duration <= max_duration:
                events.append((start, end))
        i += 1
    return events


# Эвристика для классификации поворотов
def classify_turn(v, h, k):
    if v > 50 * (3 - h) and (k > 4 or k > (h + 2)):
        return "aggressive"
    else:
        return "normal"


# Создание шаблонов (пример шаблонов для ωz и ax)
def create_gaussian_template(mean, std_dev, length):
    x = np.linspace(-3 * std_dev, 3 * std_dev, length)
    return np.exp(-((x - mean) ** 2 / (2 * std_dev ** 2)))


def create_acceleration_template(amplitude, length):
    return amplitude * np.sin(np.linspace(0, 2 * np.pi, length))


from scipy.spatial.distance import cdist


def dtw_scipy(x, y):
    # Вычисление евклидовой дистанции между каждой парой точек
    # if isinstance(y, list):
    #     y = np.concatenate(y)
    # print(y)
    D = cdist(x[:, None], y[:, None], metric='euclidean')

    # Создаем матрицу стоимости (cost matrix)
    cost = np.zeros(D.shape)
    cost[0, 0] = D[0, 0]

    for i in range(1, D.shape[0]):
        cost[i, 0] = cost[i - 1, 0] + D[i, 0]
    for j in range(1, D.shape[1]):
        cost[0, j] = cost[0, j - 1] + D[0, j]
    for i in range(1, D.shape[0]):
        for j in range(1, D.shape[1]):
            cost[i, j] = min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1]) + D[i, j]

    return cost[-1, -1]  # Возвращаем финальную стоимость


# DTW для сопоставления шаблонов
def dtw_match(event_data, templates):
    min_distance = float('inf')
    best_template = None
    for template in templates:
        # Применяем np.squeeze(), чтобы убедиться, что массив одномерный
        event_data = np.squeeze(event_data).reshape(-1)
        template = np.squeeze(template).reshape(-1)


        # Проверяем размерности перед вызовом fastdtw
        if event_data.ndim != 1 or template.ndim != 1:
            raise ValueError("Both event_data and template should be 1-D arrays")

        # Используем fastdtw для сопоставления
        # print(event_data.shape)
        distance = dtw_scipy(event_data, template)

        if distance < min_distance:
            min_distance = distance
            best_template = template
    return best_template, min_distance


# Обработка данных (пример)
def process_data(ωz, ax, v, fs=20, threshold_ωz=1):
    # Фильтрация данных
    ωz_filtered = lowpass_filter(ωz, cutoff=5, fs=fs)
    # print(type(ωz_filtered))
    ωz_filtered = np.array(ωz)

    ax_filtered = bandpass_filter(ax, lowcut=0.5, highcut=5, fs=fs)
    print(f"length {ωz_filtered.shape[0]}")

    # Обнаружение манёвров
    events = detect_maneuvers(ωz_filtered, ax_filtered, threshold_ωz, fs)
    events = [(1, ωz_filtered.shape[0] - 1)]
    if not events:
        print("No events detected.")
        return

    # Шаблоны угловой скорости (ωz) и ускорения (ax)
    length = 100
    # right, left, no
    templates_ωz = [create_gaussian_template(mean, std_dev, length) for mean, std_dev in zip([-13.1015, 17.3383, -2.7579],
                                                                                             [15.11, 4.9163, 7.3902])]
    templates_ax = [create_acceleration_template(a, length) for a in np.linspace(-4, 4)]

    # Обработка каждого события
    types = []
    for start, end in events:
        print(f"start {start}, end {end}")
        event_ωz = np.squeeze(ωz_filtered[start:end]).reshape(-1)  # Убираем лишние измерения
        event_ax = np.squeeze(ax_filtered[start:end]).reshape(-1)  # Убираем лишние измерения

        # Сопоставление с шаблонами с помощью DTW
        best_ωz_template, dist_ωz = dtw_match(event_ωz, templates_ωz)
        best_ax_template, dist_ax = dtw_match(event_ax, templates_ax)

        # Определение тяжести поворота (1-3 для ωz) и уровня ускорения (1-6 для ax)
        # h = templates_ωz.index(best_ωz_template) + 1
        # k = templates_ax.index(best_ax_template) + 1

        h = find_template_index(templates_ωz, best_ωz_template) + 1
        k = find_template_index(templates_ax, best_ax_template) + 1


        # Классификация поворота (нормальный или агрессивный)
        classification = classify_turn(v, h, k)

        if h == 1:
            maneuver_type = 'right'
        if h == 2:
            maneuver_type = 'left'
        if h == 3:
            maneuver_type = 'no'

        print(f"Detected turn: Severity {maneuver_type}, Acceleration level {k}, Classification: {classification}")
        types.append(h)
    return types


def find_template_index(template_list, target_template):
    for i, template in enumerate(template_list):
        if np.array_equal(template, target_template):
            return i
    return -1  # Возвращаем -1, если не найдено
# Пример использования
np.random.seed(42)  # Для воспроизводимости


data = pd.read_csv('/Users/vvshu/PycharmProjects/driver_project/resources/pipeline/transformed/data/maneuver_template/raw/5257-no_maneuver_1659018130487.csv')
# Примерные данные с гироскопа и акселерометра
ωz_data = data['gr_z']
ax_data = data['ac_x']  # Случайные данные ускорения
vehicle_speed = data['speed'][0]  # Скорость автомобиля в км/ч


if __name__ == '__main__':
    # Обработка данных
    process_data(ωz_data, ax_data, vehicle_speed, threshold_ωz=0.8)

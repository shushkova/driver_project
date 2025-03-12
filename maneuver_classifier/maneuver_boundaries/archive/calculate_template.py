import pandas as pd
import numpy as np
from scipy import stats

if __name__ == '__main__':
    # Шаг 1: Чтение данных из CSV файла
    df = pd.read_csv(
        '/Users/vvshu/PycharmProjects/driver_project/resources/pipeline/transformed/data/maneuver_template/raw/5257-turn_left_1659018130487.csv')
    data = df['gr_z']
    length = df.shape[0]

    # Шаг 2: Вычисление среднего и стандартного отклонения
    mean = np.mean(data)
    std_dev = np.std(data)

    print(f"Среднее: {mean}, Стандартное отклонение: {std_dev}")

    print(f"Ускорение от {df['ac_x'].min()} до {df['ac_x'].max()}")

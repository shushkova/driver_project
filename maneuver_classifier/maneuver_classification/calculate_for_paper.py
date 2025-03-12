import os
import pandas as pd
from collections import Counter

if __name__ == '__main__':

    # Укажите путь к директории с файлами маневров
    directory = "metrics_data"

    maneuver_counts = Counter()  # Словарь для хранения количества маневров

    for filename in os.listdir(directory):
        if filename.endswith(".csv"):  # Проверяем, что файл - CSV
            file_path = os.path.join(directory, filename)
            df = pd.read_csv(file_path)

            if "maneuver" in df.columns:
                maneuver_counts.update(df["maneuver"])  # Подсчет частоты маневров

    # Выводим результат
    print("Статистика маневров:")
    for maneuver, count in maneuver_counts.items():
        print(f"{maneuver}: {count}")

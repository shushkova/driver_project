import os
import pandas as pd


def calculate_trip_durations(directory):
    trip_durations = 0
    for filename in os.listdir(directory):
        if filename.endswith(".csv"):  # Предполагаем, что файлы в формате CSV
            filepath = os.path.join(directory, filename)
            df = pd.read_csv(filepath)
            if 'datetime' in df.columns:
                min_time = df['datetime'].min()
                max_time = df['datetime'].max()

                duration_ms = max_time - min_time  # Длительность в миллисекундах
                duration_sec = duration_ms / 1000  # Перевод в секунды
                if duration_sec > 0:
                    trip_durations += duration_sec
            print(trip_durations)
    return trip_durations

if __name__ == '__main__':
    # Пример использования
    directory = "/Users/vvshu/PycharmProjects/driver_project/maneuver_classifier/maneuver_classification/raw_data"
    trip_durations = calculate_trip_durations(directory)

    # Вывод результатов
    print(f"Длительность поездок: {trip_durations:.2f} секунд, {trip_durations / 60 /60:.2f} часов")

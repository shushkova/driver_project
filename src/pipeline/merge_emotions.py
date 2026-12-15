"""
Шаг 4. Склейка эмоций с манёврами по секундам.

1) Каждый клип эмоций приписывается поездке того же водителя, в интервал которой попадает момент
   события; к поездке (result_data шага 1) присоединяются эмоции всех её клипов по timestamp (outer).
   Поездки со средней скоростью < 5 км/ч пропускаются. Колонки stress_raw/stress — взвешенная сумма
   эмоций из первой версии анализа, в главе 3 не используются.
2) Поездки водителя объединяются в один файл — вход главы 3.

Вход:  MANEUVERS_DIR/result_data/<driver>_<trip_start>.csv, EMOTIONS_SECONDS_DIR/<driver>_<event_ts>.csv
Выход: MERGED_BY_TRIP_DIR/<driver>_<trip_start>.csv, COMBINED_DIR/<driver>.csv

Запуск из корня репозитория:
    python -m src.pipeline.merge_emotions
"""
import os
from collections import defaultdict

import pandas as pd

from config import COMBINED_DIR, EMOTIONS_SECONDS_DIR, MANEUVERS_DIR, MERGED_BY_TRIP_DIR


def get_id_to_timestamps(directory):
    id_timestamp_map = defaultdict(list)  # автоматически создаёт пустые списки
    for filename in os.listdir(directory):
        if filename.endswith(".mp4"):
            try:
                id_part, timestamp_part = filename[:-4].split("-")  # убираем ".mp4"/".csv", делим
                id_timestamp_map[id_part].append(int(timestamp_part))
            except ValueError:
                print(f"Ошибка разбора файла: {filename}")
        elif filename.endswith(".csv"):
            try:
                id_part, timestamp_part = filename[:-4].split("_")  # убираем ".mp4"/".csv", делим
                id_timestamp_map[id_part].append(int(timestamp_part))
            except ValueError:
                print(f"Ошибка разбора файла: {filename}")
    return dict(id_timestamp_map)


def get_trip_start_end_ts(filepath: str):
    df = pd.read_csv(filepath)
    first_value = df["datetime"].iloc[0]
    last_value = df["datetime"].iloc[-1]

    return first_value, last_value


def match_and_merge_by_trip(emotions_folder: str, trips_folder: str, destination_folder: str):
    driver_to_trips = get_id_to_timestamps(trips_folder)
    driver_to_emotions = get_id_to_timestamps(emotions_folder)

    for driver, emotions_ts in driver_to_emotions.items():
        if driver not in driver_to_trips.keys():
            print(driver)
            continue

        trips_ts = driver_to_trips[driver]

        trip_ts_to_start_end = {trip_ts: get_trip_start_end_ts(os.path.join(trips_folder, f"{driver}_{trip_ts}.csv")) for trip_ts in trips_ts}

        trip_start_ts_to_emotions_ts = defaultdict(list)
        for emotion_ts in emotions_ts:
            is_trip_found = False
            for trip_ts in trips_ts:
                start, end = trip_ts_to_start_end[trip_ts]

                if start <= emotion_ts <= end:
                    trip_start_ts_to_emotions_ts[trip_ts].append(emotion_ts)
                    is_trip_found = True
                    break

            if not is_trip_found:
                print(f"There is not trip for emotion crit event '{driver}_{emotion_ts}'")

        # then write new df based on trip df with merge emotions
        for trip_ts, emotions_ts in trip_start_ts_to_emotions_ts.items():

            trip_df = pd.read_csv(os.path.join(trips_folder, f"{driver}_{trip_ts}.csv"))

            if trip_df['speed'].mean() < 5.0:
                continue

            emotions_dfs = []
            for emotion_ts in emotions_ts:
                emotion_df = pd.read_csv(os.path.join(emotions_folder, f"{driver}_{emotion_ts}.csv"))
                emotion_df['ts'] = pd.to_datetime(emotion_df['timestamp'])
                emotion_df = emotion_df.sort_values('ts')
                emotion_df['stress_raw'] = (
                    0.4 * emotion_df['fear'] +
                    0.3 * emotion_df['anger'] +
                    0.2 * emotion_df['sadness'] +
                    0.1 * emotion_df['surprise']
                    - 0.3 * emotion_df['happiness']
                )

                emotion_df['stress'] = emotion_df.rolling('3s', on='ts')['stress_raw'] \
                    .apply(lambda x: x.mean(), raw=False)
                emotions_dfs.append(emotion_df)

            union_emotions_df = pd.concat(emotions_dfs, ignore_index=True)
            enriched_trip_df = trip_df.merge(union_emotions_df, on="timestamp", how="outer")

            save_path = os.path.join(destination_folder, f"{driver}_{trip_ts}.csv")
            enriched_trip_df.to_csv(save_path, index=False)


def scan_and_union(source_folder: str, destination_folder: str):
    files_by_driver = defaultdict(list)
    for filename in os.listdir(source_folder):
        if filename.endswith('.csv'):
            driver_id = filename.split('_')[0]
            files_by_driver[driver_id].append(os.path.join(source_folder, filename))

    for driver_id, files in files_by_driver.items():
        dfs = []
        for file in files:
            df = pd.read_csv(file)
            dfs.append(df)

        combined_df = pd.concat(dfs, ignore_index=True)
        combined_df = combined_df.sort_values('timestamp')

        output_path = os.path.join(destination_folder, f'{driver_id}.csv')
        combined_df.to_csv(output_path, index=False)

        print(f'Создан файл: {output_path}')


if __name__ == "__main__":
    MERGED_BY_TRIP_DIR.mkdir(parents=True, exist_ok=True)
    COMBINED_DIR.mkdir(parents=True, exist_ok=True)
    match_and_merge_by_trip(str(EMOTIONS_SECONDS_DIR), str(MANEUVERS_DIR / "result_data"), str(MERGED_BY_TRIP_DIR))
    scan_and_union(str(MERGED_BY_TRIP_DIR), str(COMBINED_DIR))

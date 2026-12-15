"""
Описательная статистика набора данных: водители, поездки, часы езды и видео, манёвры по типам.

Вход:  MANEUVERS_DIR/result_data/, VIDEO_DIR/, COMBINED_DIR/

Запуск из корня репозитория:
    python -m src.pipeline.dataset_stats
"""
import os
from collections import defaultdict

import pandas as pd

from config import COMBINED_DIR, MANEUVERS_DIR, VIDEO_DIR

CLIP_SECONDS = 20  # длительность клипа вокруг критического события


def trips_and_video():
    result_dir = MANEUVERS_DIR / "result_data"
    driver_to_maneuvers = defaultdict(list)
    for filename in os.listdir(result_dir):
        if '.csv' not in filename:
            continue
        driver, timestamp = filename.replace('.csv', '').split('_')
        driver_to_maneuvers[driver].append(timestamp)

    driver_to_emotions = defaultdict(list)
    for filename in os.listdir(VIDEO_DIR):
        if '.mp4' not in filename:
            continue
        driver, timestamp = filename.replace('.mp4', '').split('-')
        driver_to_emotions[driver].append(timestamp)

    total = 0
    for filename in os.listdir(result_dir):
        df = pd.read_csv(result_dir / filename)
        total += df['timestamp'].iloc[-1] - df['timestamp'].iloc[0]

    print("Водителей:", len(driver_to_maneuvers.keys()))
    print("Поездок (в т. ч. без видео):", sum(len(v) for v in driver_to_maneuvers.values()))
    print("Часов видео:", sum(len(v) for v in driver_to_emotions.values()) * CLIP_SECONDS / 3600)
    print("Часов езды, все поездки:", total / 3600)


def video_hours_in_combined():
    total = 0
    for filename in os.listdir(COMBINED_DIR):
        if not filename.endswith(".csv"):
            continue
        df = pd.read_csv(COMBINED_DIR / filename)
        df = df.dropna(subset=["start_ts"]).dropna(subset=["anger"])
        total += df.shape[0]
    print("Часов поездок с видео (секунды с манёврами и эмоциями):", total / 3600)


def maneuver_stats():
    drivers_stats = {}

    for file in os.listdir(COMBINED_DIR):
        if not file.endswith(".csv"):
            continue

        driver_id = os.path.splitext(file)[0]
        df = pd.read_csv(COMBINED_DIR / file)

        df = df[df['maneuver'].notna()]
        df = df[df["maneuver"] != "no maneuver"]
        df = df[['maneuver', 'start_ts', 'end_ts']].drop_duplicates(subset=['start_ts', 'end_ts'])
        df['duration'] = df['end_ts'] - df['start_ts']
        df = df[['maneuver', 'duration']]

        maneuver_count = df.groupby('maneuver').size()
        maneuver_all_duration = df.groupby('maneuver')['duration'].sum()

        drivers_stats[driver_id] = {m: {'count': maneuver_count[m], 'all_duration': maneuver_all_duration[m]}
                                    for m in df['maneuver'].unique()}

    total_maneuver_count = 0
    total_maneuver_duration = 0
    maneuver_count_per_type = defaultdict(int)
    maneuver_duration_per_type = defaultdict(float)

    for driver_id, maneuvers in drivers_stats.items():
        for maneuver, stats in maneuvers.items():
            total_maneuver_count += stats['count']
            total_maneuver_duration += stats['all_duration']
            maneuver_count_per_type[maneuver] += stats['count']
            maneuver_duration_per_type[maneuver] += stats['all_duration']

    average_duration_per_type = {
        m: maneuver_duration_per_type[m] / maneuver_count_per_type[m]
        for m in maneuver_count_per_type
    }

    print("Общее количество маневров:", total_maneuver_count)
    print("Общая суммарная длительность:", total_maneuver_duration)
    print("Количество маневров по типу:", dict(maneuver_count_per_type))
    print("Суммарная длительность по типу:", dict(maneuver_duration_per_type))
    print("Средняя длительность по типу маневра:", average_duration_per_type)


if __name__ == "__main__":
    trips_and_video()
    video_hours_in_combined()
    maneuver_stats()

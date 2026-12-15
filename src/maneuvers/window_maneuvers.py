"""
Определение манёвров методом скользящих окон по ряду угловой скорости gr_z.

Окно длиной `width` отсчётов идёт с шагом `step`; окно считается частью
манёвра, если |Σ gr_z| в нём (угол поворота, 1 отсчёт = 1 с) больше
`angle_threshold`. Подряд идущие такие окна склеиваются в один манёвр.

Тип — по полному углу поворота манёвра, общий классификатор
src.maneuvers.maneuver_types.classify_maneuver; участки 'no maneuver'
дополнительно режутся на 'braking'/'acceleration' по продольному ускорению
(maneuver_types.refine_by_speed).

Выход совместим с src.maneuvers.ruptures.starter.run_all: CSV с колонками
['maneuver', 'color', 'angel', 'segments_angles', 'duration', 'point1', 'point2'],
где сегменты покрывают всю поездку без пропусков (промежутки между
манёврами — сегменты 'no maneuver'), point1/point2 — секунды от начала
поездки (timestamp - timestamp[0]).
"""
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.maneuvers.maneuver_types import (METRICS_COLUMNS, classify_maneuver, longitudinal_acceleration,
                                          refine_by_speed)
from src.maneuvers.ruptures.draw_trip_maneuvers import colors
from src.utils.logger import logger

DEFAULT_WINDOW_PARAMS = {"width": 8, "step": 1, "angle_threshold": 25.0}


def find_maneuver_intervals(gyro_data: np.ndarray, width: int, step: int, angle_threshold: float) -> list[tuple[int, int]]:
    """Интервалы манёвров [start, end] (индексы отсчётов, оба конца включительно)."""
    n = len(gyro_data)
    cumsum = np.concatenate([[0.0], np.cumsum(gyro_data)])

    merged: list[list[int]] = []
    for start in range(0, max(1, n - width + 1), step):
        end = min(start + width, n)
        if abs(cumsum[end] - cumsum[start]) <= angle_threshold:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    return [(s, min(e, n - 1)) for s, e in merged]


def split_into_segments(n: int, intervals: list[tuple[int, int]]) -> list[tuple[int, int, bool]]:
    """Разбиение всей поездки на сегменты (start, end, is_maneuver), без пропусков."""
    segments = []
    cursor = 0
    for start, end in intervals:
        if start > cursor:
            segments.append((cursor, start - 1, False))
        segments.append((start, end, True))
        cursor = end + 1
    if cursor <= n - 1:
        segments.append((cursor, n - 1, False))
    return segments


def run_single(file_name: str, data_folder: str, metrics_folder: str, window_params: dict = DEFAULT_WINDOW_PARAMS):
    aggregated_df = pd.read_csv(f"{data_folder}/{file_name}", index_col="index")
    gyro_data = aggregated_df['gr_z'].to_numpy()
    timestamps = aggregated_df['timestamp'].to_numpy()
    t = timestamps - timestamps[0]

    intervals = find_maneuver_intervals(
        gyro_data, window_params["width"], window_params["step"], window_params["angle_threshold"]
    )

    segments = [(p1, p2, classify_maneuver(float(gyro_data[p1:p2 + 1].sum()), t[p2] - t[p1]) if is_maneuver
                 else 'no maneuver')
                for p1, p2, is_maneuver in split_into_segments(len(gyro_data), intervals)]
    speed = aggregated_df['speed'].to_numpy()
    segments = refine_by_speed(segments, speed, longitudinal_acceleration(speed, t))

    res = []
    for i, (p1, p2, maneuver_type) in enumerate(segments):
        angel = float(gyro_data[p1:p2 + 1].sum())
        duration = int(t[p2] - t[p1])
        res.append([maneuver_type, colors[i % len(colors)], angel, [], duration, int(t[p1]), int(t[p2])])

    metrics_df = pd.DataFrame(res, columns=METRICS_COLUMNS)
    metrics_df.to_csv(f'{metrics_folder}/{file_name}', index_label='index')
    return metrics_df


def run_all(data_folder: str, metrics_folder: str, window_params: dict = DEFAULT_WINDOW_PARAMS):
    for file_name in tqdm(sorted(os.listdir(data_folder))):
        if not file_name.endswith('.csv'):
            continue
        if os.path.isfile(f'{metrics_folder}/{file_name}'):
            logger.info(f'Skip calculation for {file_name} - result already exists.')
            continue
        try:
            run_single(file_name, data_folder, metrics_folder, window_params)
        except Exception as ex:
            logger.error(f"Error with file {file_name}: {ex}")

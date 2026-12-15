"""
Определение манёвров через PELT (ruptures) по ряду угловой скорости gr_z.

Конфигурация — лучшая по experiments/compare_ruptures/hypothesis_tests (h2,
h4, h9): мягкое tanh-сжатие gr_z к ±100°/с вместо жёсткого клипа
starter.clear_data, model="rbf", pen=1.5, min_size=6; тип — общий
классификатор src.maneuvers.maneuver_types.classify_maneuver, сегменты
'no maneuver' дополнительно режутся на 'braking'/'acceleration' по
продольному ускорению (maneuver_types.refine_by_speed).

Сдвиг границ по скорости (h7) намеренно НЕ применяется: он переносит границы
на "начало торможения — конец разгона", как в ручной разметке, а здесь
манёвр — сам поворот (ядро). Без сдвига сегменты PELT разбивают поездку без
пересечений, что и нужно формату ниже.

Выход совместим с src.maneuvers.ruptures.starter.run_all: CSV с колонками
['maneuver', 'color', 'angel', 'segments_angles', 'duration', 'point1', 'point2'];
сегменты покрывают всю поездку без пропусков, point1/point2 — секунды от
начала поездки (timestamp - timestamp[0]).
"""
import os

import numpy as np
import pandas as pd
import ruptures as rpt
from tqdm import tqdm

from src.maneuvers.maneuver_types import (METRICS_COLUMNS, classify_maneuver, longitudinal_acceleration,
                                          refine_by_speed)
from src.maneuvers.ruptures.draw_trip_maneuvers import colors
from src.utils.logger import logger

DEFAULT_PELT_PARAMS = {"pen": 1.5, "min_size": 6, "soft_clip": 100.0}
# PELT на очень длинных поездках считает слишком долго — такие файлы пропускаются, как в starter.run_all
# (1.5 МБ transformed ≈ 7800 строк ≈ 2+ часа поездки при 1 Гц)
MAX_FILE_SIZE_MB = 1.5


def soft_clip(gyro_data: np.ndarray, limit: float) -> np.ndarray:
    """Плавное сжатие выбросов к ±limit (без плоских полок жёсткого клипа)."""
    return limit * np.tanh(gyro_data / limit)


def find_segments(signal: np.ndarray, pen: float, min_size: int) -> list[tuple[int, int]]:
    """Разбиение ряда на сегменты [start, end] (индексы, оба конца включительно)."""
    change_points = rpt.Pelt(model="rbf", min_size=min_size).fit(signal).predict(pen=pen)
    starts = [0] + change_points[:-1]
    return [(s, e - 1) for s, e in zip(starts, change_points)]


def run_single(file_name: str, data_folder: str, metrics_folder: str, pelt_params: dict = DEFAULT_PELT_PARAMS):
    aggregated_df = pd.read_csv(f"{data_folder}/{file_name}", index_col="index")
    signal = soft_clip(aggregated_df['gr_z'].to_numpy(), pelt_params["soft_clip"])
    timestamps = aggregated_df['timestamp'].to_numpy()
    t = timestamps - timestamps[0]

    segments = [(p1, p2, classify_maneuver(float(signal[p1:p2 + 1].sum()), t[p2] - t[p1]))
                for p1, p2 in find_segments(signal, pelt_params["pen"], pelt_params["min_size"])]
    speed = aggregated_df['speed'].to_numpy()
    segments = refine_by_speed(segments, speed, longitudinal_acceleration(speed, t))

    res = []
    for i, (p1, p2, maneuver_type) in enumerate(segments):
        angel = float(signal[p1:p2 + 1].sum())
        duration = int(t[p2] - t[p1])
        res.append([maneuver_type, colors[i % len(colors)], angel, [], duration, int(t[p1]), int(t[p2])])

    metrics_df = pd.DataFrame(res, columns=METRICS_COLUMNS)
    metrics_df.to_csv(f'{metrics_folder}/{file_name}', index_label='index')
    return metrics_df


def run_all(data_folder: str, metrics_folder: str, pelt_params: dict = DEFAULT_PELT_PARAMS,
            max_file_size_mb: float = MAX_FILE_SIZE_MB):
    for file_name in tqdm(sorted(os.listdir(data_folder))):
        if not file_name.endswith('.csv'):
            continue
        if os.path.isfile(f'{metrics_folder}/{file_name}'):
            logger.info(f'Skip calculation for {file_name} - result already exists.')
            continue
        size_mb = os.path.getsize(f'{data_folder}/{file_name}') / 1e6
        if size_mb > max_file_size_mb:
            logger.info(f'Skip calculation for {file_name} - file has size {size_mb:.2f} mb > {max_file_size_mb} mb.')
            continue
        try:
            run_single(file_name, data_folder, metrics_folder, pelt_params)
        except Exception as ex:
            logger.error(f"Error with file {file_name}: {ex}")

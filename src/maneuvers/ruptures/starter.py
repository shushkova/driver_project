import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm
import importlib


import src.maneuvers.ruptures.calculate
import src.maneuvers.ruptures.draw_trip_maneuvers
importlib.reload(src.maneuvers.ruptures.calculate)
importlib.reload(src.maneuvers.ruptures.draw_trip_maneuvers)

from src.maneuvers.ruptures.calculate import calculate_maneuver_type, calculate_and_draw
from src.maneuvers.ruptures.draw_trip_maneuvers import colors

from src.utils.logger import logger


def clear_data(df, column_name):
    # Вычисляем 5-й и 95-й квантиль
    # lower_quantile = min(df[column_name].quantile(0.05), -100)
    # upper_quantile = max(df[column_name].quantile(0.95), 100)

    # Фильтруем данные, оставляя только те значения, которые находятся между квантилями
    # return df[(df[column_name] >= lower_quantile) & (df[column_name] <= upper_quantile)]
    df.loc[df[column_name] > 100, column_name] = 100
    df.loc[df[column_name] < -100, column_name] = -100
    return df


def run_single(file_name: str, data_folder: str, metrics_folder: str, ruptures_params: dict, plot_folder: str | None):
    res = []
    try:
        aggregated_df = pd.read_csv(f"{data_folder}/{file_name}", index_col="index")
        aggregated_df = clear_data(aggregated_df, 'gr_z')

        plot_file_path = None
        if plot_folder:
            plot_file_path = f"{plot_folder}/{file_name.replace('.csv', '.jpeg')}"

        metrics = calculate_and_draw(
            aggregated_df, ruptures_params, plot_file_path
        )

        for i, m in enumerate(metrics):
            maneuver_type = calculate_maneuver_type(angel=m.angel, duration=m.duration)
            res.append([maneuver_type, colors[i % len(colors)], *(m.values())])

    except Exception as ex:
        print(f"Error with file {file_name}")
        print(f"{ex}")

    if len(res) == 0:
        print(f"File {file_name} has 0 change points")
        return

    metrics_df = pd.DataFrame(res)
    metrics_df.columns = ['maneuver', 'color', 'angel', 'segments_angles', 'duration', 'point1', 'point2']
    metrics_df.to_csv(f'{metrics_folder}/{file_name}', index_label='index')

    return metrics_df


def run_all(data_folder: str, metrics_folder: str, ruptures_params: dict = {"pen": 4, "min_size": 6}, plot_folder: str | None = None):
    res = []
    mb_bytes = 1000*1000
    for root, dirs, file_names in os.walk(data_folder):
        for file_name in tqdm(file_names):
            if os.path.isfile(f'{metrics_folder}/{file_name}'):
                logger.info(f'Skip calculation for {file_name} - result already exists.')
                continue
                
            if os.path.getsize(f'{data_folder}/{file_name}') > 1.5*mb_bytes: # 0.5 mb in bites
                logger.info(f'Skip calculation for {file_name} - file has size > 0.5mb ({os.path.getsize(f'{data_folder}/{file_name}') / mb_bytes} mb).')
                continue
            run_single(file_name, data_folder, metrics_folder, ruptures_params, plot_folder)

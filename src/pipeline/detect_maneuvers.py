"""
Шаг 1. Сырые поездки -> ряд gr_z -> сегменты PELT -> тип манёвра для каждой секунды.

Вход:  RAW_TRIPS_DIR/<driver>_<trip_start>.csv (latitude, longitude, speed км/ч, datetime мс)
Выход: MANEUVERS_DIR/transformed_data/  — ряд gr_z, 1 Гц (TripManeuverDataAggregator.transform)
       MANEUVERS_DIR/predicted_data/    — сегменты PELT с типом (src.maneuvers.pelt_maneuvers)
       MANEUVERS_DIR/result_data/       — поездка по секундам с колонками maneuver, start_ts, end_ts

Запуск из корня репозитория:
    python -m src.pipeline.detect_maneuvers [--overwrite]
"""
import argparse
import os
import traceback
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from config import MANEUVERS_DIR, RAW_TRIPS_DIR
from src.maneuvers.pelt_maneuvers import run_all as pelt_run_all
from src.maneuvers.trip_maneuver_data_aggregator import TripManeuverDataAggregator


def make_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def execute_or_read(file_path: str, func, *args, overwrite: bool = False, with_index: bool = True):
    path = Path(file_path)
    if path.exists() and not overwrite:
        return pd.read_csv(path, index_col='index' if with_index else None)
    df = func(*args)
    df.to_csv(path, index=with_index, index_label='index' if with_index else None)
    return df


class SeparateManeuverDataAggregator:

    def __init__(self, drivers_folder="maneuver_folder", raw_data_folder="maneuvers_output", overwrite = False):
        self.transformer = TripManeuverDataAggregator()
        self.drivers_folder = drivers_folder
        self.raw_data_folder = raw_data_folder
        self.transformed_data_folder = f"{self.drivers_folder}/transformed_data"
        self.predicted_data_folder = f"{self.drivers_folder}/predicted_data"
        self.result_data_folder = f"{self.drivers_folder}/result_data"
        self.overwrite = overwrite
        make_dir(self.predicted_data_folder)

    def aggregate(self):
        self._transform_all()
        pelt_run_all(data_folder=self.transformed_data_folder, metrics_folder=self.predicted_data_folder)
        self._specify_type_maneuver()

    def _transform(self, df):
        return self.transformer.transform(df)

    def _transform_all(self):
        make_dir(self.transformed_data_folder)
        for root, dirs, file_names in os.walk(self.raw_data_folder):
            for file_name in tqdm(file_names):
                try:
                    event_df = pd.read_csv(f"{self.raw_data_folder}/{file_name}", index_col="index")
                    if event_df.shape[0] < 10:
                        print(f'Skipped {file_name} in case of low rows count')
                        continue
                    transformed_path = f"{self.transformed_data_folder}/{file_name}"
                    execute_or_read(transformed_path, self._transform, event_df, overwrite=self.overwrite)
                except Exception as ex:
                    print(f"Error with file {file_name}")
                    print(f"{str(ex)}")

    def _specify_type_maneuver(self):
        make_dir(self.result_data_folder)
        for root, dirs, file_names in os.walk(self.predicted_data_folder):
            for file_name in tqdm(file_names):
                if 'checkpoint' in file_name:
                    continue

                try:
                    event_df = pd.read_csv(f"{self.transformed_data_folder}/{file_name}", index_col="index")
                    predicted_file_path = f"{self.predicted_data_folder}/{file_name}"
                    if not os.path.isfile(predicted_file_path):
                        event_df["maneuver"] = "no maneuver"
                        continue

                    predicted_df = pd.read_csv(predicted_file_path, index_col="index")
                    event_df["t"] = event_df["timestamp"] - event_df['timestamp'].iloc[0]

                    # Функция для определения маневра
                    def get_maneuver(t):
                        row = predicted_df[(predicted_df['point1'] <= t) & (predicted_df['point2'] >= t)]
                        return row['maneuver'].values[0] if not row.empty else 'no maneuver'

                    def get_point1(t):
                        row = predicted_df[(predicted_df['point1'] <= t) & (predicted_df['point2'] >= t)]
                        return row['point1'].values[0]
                    def get_point2(t):
                        row = predicted_df[(predicted_df['point1'] <= t) & (predicted_df['point2'] >= t)]
                        return row['point2'].values[0]

                    # Добавляем колонку с маневром
                    event_df['maneuver'] = event_df['t'].apply(get_maneuver)
                    event_df['start_ts'] = event_df['timestamp'].iloc[0] + event_df['t'].apply(get_point1)
                    event_df['end_ts'] = event_df['timestamp'].iloc[0] + event_df['t'].apply(get_point2)

                    result_path = f"{self.result_data_folder}/{file_name}"
                    event_df.to_csv(result_path, index=True, index_label='index')
                except Exception as ex:
                    print(f"Error with file {file_name}")
                    print(f"{str(ex)}")
                    print(traceback.format_exc())
                    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overwrite", action="store_true", help="пересчитать уже преобразованные поездки")
    args = parser.parse_args()
    SeparateManeuverDataAggregator(drivers_folder=str(MANEUVERS_DIR), raw_data_folder=str(RAW_TRIPS_DIR),
                                   overwrite=args.overwrite).aggregate()

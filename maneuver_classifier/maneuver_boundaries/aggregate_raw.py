import os

import pandas as pd
from tqdm import tqdm

from aggregators.exceptions import InvalidSpeedValues
from aggregators.maneuver_data_aggregator_v3 import DbV3DriverManeuverDataAggregator
from common.constants import PROJECT_FOLDER


def read(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def aggregate(maneuver_data_aggregator, original_df) -> pd.DataFrame:
    aggregated_df = maneuver_data_aggregator._transform(original_df)
    aggregated_df = clear_data(aggregated_df)
    aggregated_df['ac'] = aggregated_df['ac_x'] * aggregated_df['ac_x'] + aggregated_df['ac_y'] * aggregated_df['ac_y']
    return aggregated_df


def clear_data_by_5_quantile(df, column_name):
    # Вычисляем 5-й и 95-й квантиль
    lower_quantile = df[column_name].quantile(0.05)
    upper_quantile = df[column_name].quantile(0.95)

    # Фильтруем данные, оставляя только те значения, которые находятся между квантилями
    return df[(df[column_name] >= lower_quantile) & (df[column_name] <= upper_quantile)]


def clear_data(df):
    columns = ['speed', 'gr_z', 'ac_x']
    for column in columns:
        df = clear_data_by_5_quantile(df, column)
    df = DbV3DriverManeuverDataAggregator.interpolate_df(df, df.columns.tolist())
    df['speed'] = df['speed'].apply(lambda x: max(x, 0))
    df['gr_z'] = df[['gr_z', 'speed']].apply(lambda x: x['gr_z'] if x['speed'] > 5 else 0, axis=1)

    df['timestamp'] = df['datetime'] // 1000
    return df


def run(raw_folder: str, result_folder: str):
    maneuver_data_aggregator = DbV3DriverManeuverDataAggregator(id=2000)  #

    for root, dirs, file_names in os.walk(raw_folder):
        for file_name in tqdm(file_names):
            try:
                original_df = read(os.path.join(raw_folder, file_name))
                original_df.sort_values(by='datetime', inplace=True)
                original_df.reset_index(inplace=True)
                path = os.path.join(result_folder, file_name)
                aggregated_df = aggregate(maneuver_data_aggregator, original_df)

                aggregated_df.to_csv(path, index_label='index')
            except InvalidSpeedValues:
                print(f"File {file_name} has all invalid speed values.")
            except Exception as ex:
                print(f"Error with file {file_name}")
                print(f"{ex}")


if __name__ == '__main__':
    raw_folder = '/Users/vvshu/PycharmProjects/driver_project/maneuver_classifier/maneuver_templates/raw_data'
    result_folder = '/Users/vvshu/PycharmProjects/driver_project/maneuver_classifier/maneuver_templates/aggregated_data'
    run(raw_folder, result_folder)

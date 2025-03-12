import math
import os

import pandas as pd

from aggregators.maneuver_data_aggregator_v3 import DbV3DriverManeuverDataAggregator
from maneuver_data_aggregator import DbDriverManeuverDataAggregator
from pipeline_runner.visualization import visualize


def read(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def aggregate(maneuver_data_aggregator, original_df, path) -> pd.DataFrame:
    aggregated_df = maneuver_data_aggregator._transform(original_df)
    aggregated_df = clear_data(aggregated_df)
    aggregated_df['ac'] = aggregated_df['ac_x'] * aggregated_df['ac_x'] + aggregated_df['ac_y'] * aggregated_df['ac_y']
    file_path = f"/Users/vvshu/PycharmProjects/driver_project/resources/pipeline/transformed/{path}"
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    aggregated_df.to_csv(file_path, index_label='index')
    return aggregated_df


def clear_data_by_5_quantile(df, column_name):
    # Вычисляем 5-й и 95-й квантиль
    lower_quantile = df[column_name].quantile(0.005)
    upper_quantile = df[column_name].quantile(0.995)

    # Фильтруем данные, оставляя только те значения, которые находятся между квантилями
    return df[(df[column_name] >= lower_quantile) & (df[column_name] <= upper_quantile)]


def remove_outliers_median(df, column_name, threshold=2):
    # Рассчитываем медиану и среднее абсолютное отклонение (MAD)
    # Результирующий DataFrame
    filtered_dfs = []

    # Приводим данные к float (если это необходимо)
    df['angel'] = pd.to_numeric(df['angel'], errors='coerce')
    # Группируем данные по столбцу 'maneuver'
    for maneuver_type, group in df.groupby('maneuver'):
        median = group[column_name].median().values[0]
        mad = (group[column_name] - median).abs().median().values[0]

        print(f"Processing maneuver: {maneuver_type}")
        print(f"Group size before filtering: {len(group)}")
        # Определяем границы выбросов
        lower_bound = median - threshold * mad
        upper_bound = median + threshold * mad
        # Фильтруем данные
        filtered_df = group[(group['angel'].astype('float') >= lower_bound) & (group['angel'].astype('float') <= upper_bound)]
        print(f"Group size after filtering: {len(filtered_df)}")
        filtered_dfs.append(filtered_df)

    # Объединяем все отфильтрованные группы обратно в один DataFrame
    return pd.concat(filtered_dfs, ignore_index=True)


def clear_data_by_10_quantile_by_maneuver(df, column_name):
    # Результирующий DataFrame
    filtered_dfs = []
    # Группируем данные по столбцу 'maneuver'
    for maneuver_type, group in df.groupby('maneuver'):
        # Вычисляем 10-й и 90-й квантили для текущей группы
        lower_quantile = group[column_name].quantile(0.01).values[0]
        upper_quantile = group[column_name].quantile(0.99).values[0]

        # print(group.head())
        #
        # print(f"Processing maneuver: {maneuver_type}")
        # print(f"Lower quantile ({column_name}): {lower_quantile}")
        # print(f"Upper quantile ({column_name}): {upper_quantile}")
        # print(f"Group size before filtering: {len(group)}")
        #
        # Фильтруем данные текущей группы
        # print("filtered", group[group['angel'].astype('float') >= float(lower_quantile)].head())
        filtered_group = group[(group['angel'] >= lower_quantile) & (group['angel'] <= upper_quantile)]
        # print('group', filtered_group)
        # print(f"Group size after filtering: {len(filtered_group)}")
        # Добавляем фильтрованную группу в общий список
        filtered_dfs.append(filtered_group)

    # Объединяем все отфильтрованные группы обратно в один DataFrame
    return pd.concat(filtered_dfs, ignore_index=True)


def clear_data(df):
    columns = ['speed', 'gr_z', 'ac_x']
    for column in columns:
        df = clear_data_by_5_quantile(df, column)
    df = DbV3DriverManeuverDataAggregator.interpolate_df(df, df.columns.tolist())
    df['timestamp'] = df['datetime'] // 1000
    return df


def run():
    maneuver_data_aggregator = DbV3DriverManeuverDataAggregator(id=2000)  #
    # simple_aggregator = DbDriverManeuverDataAggregator(id=2000)  # тут просто разворачиваем массив данных гироскопа в 3 колонки
    # paths = ['/data/maneuver_template/raw/5257-no_maneuver_1659018130487.csv']
    # paths = ['/data/maneuver_template/raw/pure_stat_event_new_202410212247.csv']
    paths = ['resources/templates/raw/5257-right_no_1658315716725_1658317676218-1658317712211.csv']
    for path in paths:
        original_df = read(f"/Users/vvshu/PycharmProjects/driver_project/{path}")
        original_df.sort_values(by='datetime', inplace=True)
        original_df.reset_index(inplace=True)

        aggregated_df = aggregate(maneuver_data_aggregator, original_df, path)

        visualize(original_df, aggregated_df, path)
        # TODO : classify maneuver type


if __name__ == '__main__':
    run()

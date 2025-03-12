import math
import os

import numpy as np
import pandas as pd
from similaritymeasures import similaritymeasures
from tqdm import tqdm

from aggregators.maneuver_data_aggregator_v3 import DbV3DriverManeuverDataAggregator
from common.constants import DATA_FOLDER
from comparasion import calculate_initial_vector, calculate_coordinates, euclidean_distance

aggregator = DbV3DriverManeuverDataAggregator(id=2001)


def measure_length(coords):
    full_l = 0

    for i in range(1, len(coords)):
        prev = coords[i - 1]
        curr = coords[i]

        delta_x = curr[0] - prev[0]
        delta_y = curr[1] - prev[1]

        full_l += math.sqrt(delta_x * delta_x + delta_y * delta_y)
    return full_l


def calculate(df) -> list:
    df = aggregator._transform(df)
    initial_vector = calculate_initial_vector(df)
    origin_df = df[['x', 'y']]
    df = df[['speed', 'gr_x', 'gr_y', 'gr_z']]
    df = calculate_coordinates(df, initial_vector)

    size = df.shape[0]

    df_coord = df['coordinate'].apply(lambda r: (r[0], r[1])).values.tolist()
    origin_coord = list(zip(origin_df.x, origin_df.y))

    length = measure_length(df_coord)

    exp_data = np.zeros((size, 2))
    exp_data = df_coord

    # Generate random numerical data
    num_data = np.zeros((size, 2))
    num_data = origin_coord

    f_dist = similaritymeasures.frechet_dist(exp_data, num_data)
    return [f_dist, length]


def walk_data_and_calculate(driver_id: str, calculation_func, writer):
    raw_data_folder = f"../{DATA_FOLDER}/dataset-driver-{driver_id}/maneuver_data/raw_data"
    for root, dirs, file_names in os.walk(raw_data_folder):
        for file_name in tqdm(file_names):
            try:
                event_df = pd.read_csv(f"{raw_data_folder}/{file_name}", index_col="index")
                event_df = event_df[event_df["speed"] > 10]
                if event_df.shape[0] < 10:
                    continue
                result = calculation_func(event_df)
                full_result_row = [driver_id, file_name.replace('.csv', '')] + result
                writer.writerow(full_result_row)
            except Exception as ex:
                print(f"Error with file {file_name}")
                print(f"{ex}")


if __name__ == '__main__':
    # # print(measure_length([(0, 0), (1, 0), (1, 5), (2, 6)])) # 7.4
    # ids = [4154, 4160]
    # ids = [str(id) for id in ids]
    # with open(f"./results/result_{','.join(ids)}.csv", "w+") as file:
    #     writer = csv.writer(file, delimiter=',')
    #     for driver_id in ids:
    #         walk_data_and_calculate(driver_id, calculate, writer)
    #
    df = pd.read_csv('/Users/vvshu/PycharmProjects/driver_project/trajectory_calculation/results/2024-08-12.csv',
                     header=None)
    df.columns = ['driver', 'timestamp', 'score', 'total_way']
    print(df[(df.score < 100) & (df.total_way > 0)].score.mean())
    df = df[(df.score < 100) & (df.total_way > 0) & (df.total_way < 800)]
    print(np.mean((df.score / df.total_way).to_list()))
    print(df.describe())

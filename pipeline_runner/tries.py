import os

import pandas as pd
from matplotlib import pyplot as plt

from aggregators.maneuver_data_aggregator_v3 import DbV3DriverManeuverDataAggregator



if __name__ == '__main__':
    s_lat, s_lon = 59.997956666666674, 30.23526
    e_lat, e_lon = 59.998036666666664, 30.233863333333336

    print('between lon')
    print('dist ', DbV3DriverManeuverDataAggregator.dist(start_lat=s_lat, start_lon=s_lon, curr_lat=s_lat, curr_lon=e_lon))

    print('between lat')
    print('dist ', DbV3DriverManeuverDataAggregator.dist(start_lat=s_lat, start_lon=s_lon, curr_lat=e_lat, curr_lon=s_lon))

    file_path = f"/Users/vvshu/PycharmProjects/driver_project/resources/pipeline/pretransformed/data/maneuver_template/raw/5257-no_maneuver_1659018130487.csv"
    df = pd.read_csv(file_path)
    df = df[0: 16]
    plt.plot(df['x'], df['y'], linestyle='--', marker='o', color='b', label='line with marker')
    file_path = file_path.replace('.csv', '.jpeg')
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    plt.savefig(file_path)
    plt.close()

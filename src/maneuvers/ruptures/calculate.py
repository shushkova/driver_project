import os
from dataclasses import dataclass
from typing import List

import pandas as pd
import ruptures as rpt

from src.maneuvers.ruptures.draw_trip_maneuvers import draw_trajectory_different_colours, \
    draw_trajectory_and_maneuver_boards


@dataclass
class ManeuverMetrics:
    angel: float
    segments: List[int]
    duration: int
    start: int
    end: int

    def values(self):
        return self.angel, self.segments, self.duration, self.start, self.end


# def get_grouped(aggregated_df: pd.DataFrame) -> pd.DataFrame:
#     grouped = aggregated_df.groupby('timestamp').mean()
#     grouped.reset_index(inplace=True)
#     start_t = grouped['timestamp'].iloc[0]
#     grouped['t'] = (grouped['timestamp'] - start_t) * 10
#     grouped['gr_z'] = grouped['gr_z'].rolling(window=2, min_periods=1).mean()

#     return grouped


def get_gyro_data(aggregated_df: pd.DataFrame):
    gyro_data = aggregated_df['gr_z'].values
    return gyro_data


def calculate_change_points(gyro_data, ruptures_params: dict) -> List[int]:
    # Метод Ruptures для детекции точек изменений
    algo = rpt.Pelt(model="rbf", min_size=ruptures_params["min_size"]).fit(gyro_data)
    change_points = algo.predict(
        pen=ruptures_params["pen"]  # Гиперпараметр 'pen' регулирует чувствительность
    )

    return change_points


def get_metrics(gyro_data, change_points: List[int]) -> List[ManeuverMetrics]:
    if len(change_points) < 2:
        angel = sum(gyro_data)
        return [
            ManeuverMetrics(
                angel=angel,
                segments=[],
                duration=gyro_data.shape[0],
                start=0,
                end=gyro_data.shape[0]
            )
        ]

    res = []

    for p1, p2 in list(zip([0] + [p + 1 for p in change_points], change_points + [gyro_data.shape[0]])):
        if p1 == p2:
            continue
        angel = sum(gyro_data[p1:p2])

        metrics = ManeuverMetrics(
            angel=angel,
            segments=[],
            duration=(p2 - p1),
            start=p1,
            end=p2
        )
        res.append(metrics)
    return res


def calculate_and_draw(aggregated_df: pd.DataFrame, ruptures_params: dict, plot_file_path: str | None):
    gyro_data = get_gyro_data(aggregated_df)
    change_points = calculate_change_points(gyro_data, ruptures_params)

    metrics = get_metrics(gyro_data, change_points)

    if plot_file_path:
        start_dt = aggregated_df['datetime'].iloc[0]
        aggregated_df['t'] = (aggregated_df['datetime'] - start_dt) // 1000

        draw_trajectory_different_colours(
            aggregated_df=aggregated_df,
            change_points=change_points,
            file_path=plot_file_path.replace('.jpeg', '_trajectory.jpeg'),
        )

        draw_trajectory_and_maneuver_boards(
            aggregated_df=aggregated_df,
            change_points=change_points,
            file_path=plot_file_path.replace('.jpeg', '_trajectory_with_boards.jpeg'),
        )

    return metrics

def calculate_maneuver_type(angel, duration) -> str:
    if duration < 2.5:  # 2.5 cекунд
        return 'no maneuver'
    if -20 > angel > -80:
        return 'right'
    elif 40 < angel < 80:
        return 'left'
    elif angel > 95 and angel < 200:
        return 'total left'
    elif angel < -80 and angel > -180:
        return 'total right'
    # elif angel < 5 and angel > -5:
    #     return 'line change'
    else:
        return 'no maneuver'

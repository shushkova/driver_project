import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ruptures as rpt
from matplotlib.ticker import MultipleLocator
from tqdm import tqdm

from common.constants import PROJECT_FOLDER
from pipeline_runner.runner import clear_data_by_5_quantile

colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'w']


def draw_trajectory_different_colours(aggregated_df, gyro_data, grouped, change_points, filename, file_path, step=1):
    fig, axis = plt.subplots(figsize=(30, 12))
    change_points = [cp * step for cp in change_points]

    # way by gps coordinates
    plt.subplots_adjust(hspace=0.4)  # Увеличить вертикальный интервал между графиками

    axis.set_title("Calculated trajectory")
    axis.set_aspect('equal', adjustable='datalim')  # Устанавливает одинаковый масштаб по осям
    axis.xaxis.set_major_locator(MultipleLocator(50))  # Шаг 1 для оси X
    axis.yaxis.set_major_locator(MultipleLocator(50))  # Шаг 1 для оси Y
    axis.legend()
    axis.grid()

    for i, (p1, p2) in enumerate(list(zip([0] + change_points, change_points + [aggregated_df.shape[0]]))):
        # Фильтруем данные для выделения по индексам
        x_highlight = aggregated_df['x'].iloc[p1:p2 + 1]
        y_highlight = aggregated_df['y'].iloc[p1:p2 + 1]

        # # Основные данные, исключая выделенную часть
        # x_rest = pd.concat([aggregated_df['x'].iloc[:p1], aggregated_df['x'].iloc[p2 + 1:]])
        # y_rest = pd.concat([aggregated_df['y'].iloc[:p1], aggregated_df['y'].iloc[p2 + 1:]])

        # # График остальных данных
        # axis[0].plot(x_rest, y_rest, '-b.', linewidth=1, label='Main trajectory')
        # График выделенных данных
        axis.plot(x_highlight, y_highlight, f'-{colors[i % len(colors)]}.', linewidth=2, label='Highlighted range')
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    plt.savefig(file_path)
    plt.close()


def draw_trajectory_and_maneuver_boards(aggregated_df, gyro_data, grouped, change_points, filename, file_path, step=1):
    fig, axis = plt.subplots(3, 1, figsize=(20, 34), gridspec_kw={'height_ratios': [1, 1, 1]})
    change_points = [cp * step for cp in change_points]

    # way by gps coordinates
    plt.subplots_adjust(hspace=0.25)  # Увеличить вертикальный интервал между графиками

    axis[0].set_title("Calculated trajectory", fontsize=27)
    axis[0].set_aspect('equal', adjustable='datalim')  # Устанавливает одинаковый масштаб по осям
    axis[0].xaxis.set_major_locator(MultipleLocator(50))  # Шаг 1 для оси X
    axis[0].yaxis.set_major_locator(MultipleLocator(50))  # Шаг 1 для оси Y
    axis[0].get_xaxis().set_visible(False)
    axis[0].get_yaxis().set_visible(False)
    axis[0].legend()
    axis[0].grid()

    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'w']
    for i, (p1, p2) in enumerate(list(zip([0] + change_points, change_points + [aggregated_df.shape[0]]))):
        # Фильтруем данные для выделения по индексам
        x_highlight = aggregated_df['x'].iloc[p1:p2 + 1]
        y_highlight = aggregated_df['y'].iloc[p1:p2 + 1]

        # # Основные данные, исключая выделенную часть
        # x_rest = pd.concat([aggregated_df['x'].iloc[:p1], aggregated_df['x'].iloc[p2 + 1:]])
        # y_rest = pd.concat([aggregated_df['y'].iloc[:p1], aggregated_df['y'].iloc[p2 + 1:]])

        # # График остальных данных
        # axis[0].plot(x_rest, y_rest, '-b.', linewidth=1, label='Main trajectory')
        # График выделенных данных
        axis[0].plot(x_highlight, y_highlight, f'-{colors[i % len(colors)]}.', linewidth=2, label='Highlighted range')

    # Визуализация данных угловой скорости и точек изменений
    # axis[1].plot(aggregated_df['t'], gyro_data, label="Угловая скорость (гироскоп)")
    for cp in change_points:
        axis[1].axvline(cp, color="red", linestyle="--",
                        label=f"Point of changes: {cp}" if 'Point' not in plt.gca().get_legend_handles_labels()[
                            1] else None)

    axis[1].plot(grouped['t'], grouped['gr_z'],
                 color="grey", linestyle="--",
                 label="Average angular velocity")

    axis[1].set_title("Boundaries detection with Ruptures", fontsize=27)
    axis[1].set_xlabel(f"Time - 0.1 sec", fontsize=24)
    axis[1].set_ylabel("Angular velocity, degree/sec", fontsize=24)
    axis[1].legend()
    axis[1].grid()

    angel = sum(gyro_data[change_points[0]:change_points[-1]]) * step * 0.1

    # fig.text(0.95, 0.5, f'Angle - {angel}',
    #          fontsize=12,
    #          color='black',
    #          verticalalignment='top',
    #          horizontalalignment='right',
    #          bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))  # Стиль плашки

    # Визуализация данных линейной скорости
    axis[2].set_title("Linear velocity", fontsize=27)
    axis[2].plot(aggregated_df['t'], aggregated_df['speed'], '-b.', linewidth=1)
    axis[2].set_xlabel(f"Time - {'0.1 sec' if filename == 'original' else 'сек'}", fontsize=20)
    axis[2].set_ylabel("Linear speed, km/h", fontsize=24)
    axis[2].legend()

    fig.text(0.95, 0.95,
             f'MAX speed - {aggregated_df["speed"].max()}\nMIN speed - {aggregated_df["speed"].min()}\nAVG speed - {aggregated_df["speed"].mean()}',
             fontsize=24,
             color='black',
             verticalalignment='top',
             horizontalalignment='right',
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))  # Стиль плашки

    # Вывод результатов
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    plt.savefig(file_path)
    plt.close()


def calculate_and_draw(aggregated_df, filename, plot_file_path: str | None, granulation_type='ms'):
    step = 1 if granulation_type == 'ms' else 10

    gyro_data = aggregated_df['gr_z'].values

    start_dt = aggregated_df['datetime'].iloc[0]
    aggregated_df['t'] = (aggregated_df['datetime'] - start_dt) // 100

    grouped = aggregated_df.groupby('timestamp').mean()
    grouped.reset_index(inplace=True)
    start_t = grouped['timestamp'].iloc[0]
    grouped['t'] = (grouped['timestamp'] - start_t) * 10
    grouped['gr_z'] = grouped['gr_z'].rolling(window=2, min_periods=1).mean()

    if granulation_type == 'sec':
        gyro_data = grouped['gr_z'].values

    # Метод Ruptures для детекции точек изменений
    algo = rpt.Pelt(model="rbf").fit(gyro_data)
    change_points = algo.predict(
        pen=3 if filename == 'original' else 4
    )  # Гиперпараметр 'pen' регулирует чувствительность
    if len(change_points) < 2:
        # change_points = (0, 0)
        return

    if plot_file_path:
        draw_trajectory_different_colours(
            aggregated_df=aggregated_df,
            gyro_data=gyro_data,
            grouped=grouped,
            change_points=change_points,
            filename=filename,
            file_path=plot_file_path.replace('.jpeg', '_trajectory.jpeg'),
            step=step
        )

        draw_trajectory_and_maneuver_boards(
            aggregated_df=aggregated_df,
            gyro_data=gyro_data,
            grouped=grouped,
            change_points=change_points,
            filename=filename,
            file_path=plot_file_path,
            step=step
        )

    res = []

    for p1, p2 in list(zip([0] + change_points, change_points + [aggregated_df.shape[0]])):
        angel = sum(gyro_data[p1:p2]) * step * 0.1

        # segments_angles = [sum(gyro_data[p1:p2]) * step * 0.1 for point in
        #                    range(1, len(change_points))]

        res.append((angel, [], (p2 - p1) * step * 0.1,))
    return res


def calculate_maneuver_type(angel, duration) -> str:
    if duration < 25:
        return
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


def run(data_folder: str, metrics_folder: str, plot_folder: str | None = None, is_template: bool = False):
    res = []
    for root, dirs, file_names in os.walk(data_folder):
        for file_name in tqdm(file_names):
            res = []
            try:
                aggregated_df = pd.read_csv(f"{data_folder}/{file_name}", index_col="index")
                aggregated_df = clear_data_by_5_quantile(aggregated_df, 'gr_z')

                plot_file_path = None
                if plot_folder:
                    plot_file_path = f"{plot_folder}/{file_name.replace('.csv', '.jpeg')}"
                metrics = calculate_and_draw(
                    aggregated_df, "original", plot_file_path, 'sec'
                )

                # if is_template:
                #     maneuver_type = '_'.join(file_name.split("_")[3:-1])
                # else:
                #     maneuver_type = calculate_maneuver_type(angel=metrics[0])
                #
                # res.append([maneuver_type, *metrics])

                for i, m in enumerate(metrics):
                    if is_template:
                        maneuver_type = '_'.join(file_name.split("_")[3:-1])
                    else:
                        maneuver_type = calculate_maneuver_type(angel=m[0], duration=m[2])
                    res.append([maneuver_type, colors[i % len(colors)], *m])

            except Exception as ex:
                print(f"Error with file {file_name}")
                print(f"{ex}")

            if len(res) == 0:
                print(f"File {file_name} has 0 change points")
                continue

            metrics_df = pd.DataFrame(res)
            metrics_df.columns = ['maneuver', 'color', 'angel', 'segments_angles', 'duration']
            metrics_df.to_csv(f'{metrics_folder}/{file_name}', index_label='index')

    return metrics_df


if __name__ == '__main__':
    print("""
'b'	Синий
'g'	Зеленый
'r'	Красный
'c'	Голубой (Cyan)
'm'	Пурпурный (Magenta)
'y'	Желтый
'k'	Черный (Black)
'w'	Белый""")
    # data_folder = f"{PROJECT_FOLDER}/maneuver_classifier/maneuver_templates/aggregated_data"
    # plot_folder = f"{PROJECT_FOLDER}/maneuver_classifier/maneuver_templates/plots"

    data_folder = f"{PROJECT_FOLDER}/maneuver_classification/raw_data/"
    plot_folder = f"{PROJECT_FOLDER}/maneuver_classification/transformed_data/"

    metrics_df = run(data_folder=data_folder, plot_folder=plot_folder, is_template=True)
    metrics_df.to_csv(f'{PROJECT_FOLDER}/maneuver_classifier/maneuver_templates/rpt/metrics', index_label='index')

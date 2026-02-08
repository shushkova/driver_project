import os

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', 'w']


def draw_trajectory_different_colours(aggregated_df: pd.DataFrame, change_points, file_path):
    fig, axis = plt.subplots(figsize=(30, 12))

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


def draw_trajectory_and_maneuver_boards(aggregated_df, change_points, file_path):
    fig, axis = plt.subplots(3, 1, figsize=(20, 34), gridspec_kw={'height_ratios': [1, 1, 1]})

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

    axis[1].plot(aggregated_df['t'], aggregated_df['gr_z'],
                 color="grey", linestyle="--",
                 label="Average angular velocity")

    axis[1].set_title("Boundaries detection with Ruptures", fontsize=27)
    axis[1].set_xlabel(f"Time - sec", fontsize=24)
    axis[1].set_ylabel("Angular velocity, degree/sec", fontsize=24)
    axis[1].legend()
    axis[1].grid()

    # angel = sum(gyro_data[change_points[0]:change_points[-1]]) * step * 0.1

    # fig.text(0.95, 0.5, f'Angle - {angel}',
    #          fontsize=12,
    #          color='black',
    #          verticalalignment='top',
    #          horizontalalignment='right',
    #          bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))  # Стиль плашки

    # Визуализация данных линейной скорости
    axis[2].set_title("Linear velocity", fontsize=27)
    axis[2].plot(aggregated_df['t'], aggregated_df['speed'], '-b.', linewidth=1)
    axis[2].set_xlabel(f"Time - sec", fontsize=20)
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

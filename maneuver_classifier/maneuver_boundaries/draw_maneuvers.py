import itertools
import os
import attrs
import pandas as pd
from matplotlib import pyplot as plt

from tqdm import tqdm

from maneuver_classifier.full_template import lowpass_filter
from pipeline_runner.runner import clear_data_by_5_quantile
from pipeline_runner.visualization import _calculate_coordinates

file_name_format = "{driver_id}-{maneuver_type}-{datetime_start}-{start_ts}-{end_ts}-*.csv"
resources_folder = '/Users/vvshu/PycharmProjects/driver_project/resources/templates'
templates_folder = f'{resources_folder}/aggregated'
plots_folder = f'{resources_folder}/plots'


@attrs.define
class Template:
    driver_id: int
    type: str
    path: str
    datetime_start: int
    start_ts: int
    end_ts: int

    @property
    def name(self):
        return os.path.basename(self.path)


def draw():
    templates = find_templates_files()

    for template in templates:
        visualize_trip(os.path.basename(template.path))

    templates.sort(key=lambda t: t.type)
    type_to_templates = [(type, list(templates)) for type, templates in itertools.groupby(templates, lambda t: t.type)]
    for type, templates in type_to_templates:
        draw_typed_templates(type, templates)


def find_templates_files():
    templates = []
    for file_name in tqdm(os.listdir(templates_folder)):
        full_path = os.path.join(templates_folder, file_name)
        if not os.path.isfile(full_path):
            continue
        params = file_name.replace('.csv', '').split("-")
        templates.append(
            Template(
                driver_id=int(params[0]),
                type=params[1],
                path=full_path,
                datetime_start=int(params[2]),
                start_ts=int(params[3]),
                end_ts=int(params[4]),
            )
        )
    return templates


def draw_typed_templates(type, templates):
    if len(templates) == 1:
        template = templates[0]
        df = pd.read_csv(template.path)
        fig = plt.figure(figsize=(14, 9))
        plt.tick_params(labelsize=35)
        plt.tight_layout()
        plt.title(f'Maneuver type {type}', fontsize=35)
        plt.plot(df['datetime'], df['gr_z'], '-r', linewidth=3)
        plt.savefig(f'{plots_folder}/{type}_gr_z.png', bbox_inches='tight')
        plt.close()

        return

    fig, axis = plt.subplots(len(templates), 4, figsize=(25, 30))
    # plt.tick_params(labelsize=35)
    # plt.tight_layout()
    fig.suptitle(f'Maneuver type {type}', fontsize=15)
    for idx, template in enumerate(templates):
        df = pd.read_csv(template.path)

        axis[idx][0].plot(df['datetime'], df['gr_z'], '-b.', linewidth=2)
        axis[idx][0].set_title(f'Maneuver {template.name}', fontsize=20)

        q_df = clear_data_by_5_quantile(df, 'gr_z')

        axis[idx][1].plot(q_df['datetime'], q_df['gr_z'], '-b.', linewidth=2)
        axis[idx][1].set_title(f'Quantile 5', fontsize=20)

        filtered = lowpass_filter(df['gr_z'], cutoff=5, fs=20)
        axis[idx][2].plot(filtered, '-b.', linewidth=2)
        axis[idx][2].set_title(f'Filtered', fontsize=20)

        axis[idx][3].set_title("Calculated trajectory")
        axis[idx][3].plot(df['x'], df['y'], '-b.', linewidth=1)


    plt.savefig(f'{plots_folder}/{type}_gr_z.png', bbox_inches='tight')
    plt.close()


def visualize_trip(file_name):
    # TODO : visualize data (way by gps coordinates, way by calculated coordinates, way by speed and gyro data)
    try:
        original_df = pd.read_csv(f"{resources_folder}/raw/{file_name}")
    except Exception:
        return

    aggregated_df = pd.read_csv(f"{templates_folder}/{file_name}")

    fig, axis = plt.subplots(1, 3)
    # way by gps coordinates

    original_gps_coordinate_df = original_df[['longitude', 'latitude']].drop_duplicates()
    axis[0].set_title("GPS trajectory")
    axis[0].xaxis.set_major_locator(plt.MultipleLocator(1))
    axis[0].plot(original_gps_coordinate_df['longitude'], original_gps_coordinate_df['latitude'], '-b.', linewidth=1)

    # way by calculated coordinates
    axis[1].set_title("Calculated trajectory")
    axis[1].plot(aggregated_df['x'], aggregated_df['y'], '-b.', linewidth=1)

    # way by coordinates from speed and gyro data
    calculated_df = _calculate_coordinates(aggregated_df)
    axis[2].set_title("Speed and gyro trajectory")
    axis[2].plot(calculated_df['x'], calculated_df['y'], '-b.', linewidth=1)
    # calculated_file_path = f"{resources_folder}/visualization/"
    # os.makedirs(os.path.dirname(calculated_file_path), exist_ok=True)
    # calculated_df.to_csv(calculated_file_path, index_label='index')

    # save
    file_path = f"{resources_folder}/visualization/{file_name}"
    file_path = file_path.replace('.csv', '.png')
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    plt.savefig(file_path)
    plt.close()


if __name__ == '__main__':
    # draw()
    visualize_trip('pure_stat_event_new_202411122225.csv')

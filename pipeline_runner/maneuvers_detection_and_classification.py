from common.constants import PROJECT_FOLDER
from maneuver_boundaries import ruptures_calc
from maneuver_classifier.maneuver_boundaries import aggregate_raw

if __name__ == '__main__':
    # raw_data_folder = f"{PROJECT_FOLDER}/data/dataset-driver-2/maneuver_data/raw_data"
    # transformed_folder = f"{PROJECT_FOLDER}/data/dataset-driver-2/maneuver_data/transformed_data"
    raw_data_folder = f"{PROJECT_FOLDER}/maneuver_classifier/maneuver_classification/raw_data/"
    transformed_folder = f"{PROJECT_FOLDER}/maneuver_classifier/maneuver_classification/transformed_data/"
    plot_data = f"{PROJECT_FOLDER}/maneuver_classifier/maneuver_classification/plot_data/"
    metrics_folder = f"{PROJECT_FOLDER}/maneuver_classifier/maneuver_classification/metrics_data/"

    aggregate_raw.run(
        raw_folder=raw_data_folder,
        result_folder=transformed_folder
    )

    ruptures_calc.run(data_folder=transformed_folder, plot_folder=plot_data, metrics_folder=metrics_folder)

DATA_FOLDER = './data'
EMOTIONS = ["anger", "disgust", "fear", "happiness", "sadness", "surprise", "neutral"]

STEP_MS = 100

PROJECT_FOLDER = '/Users/vvshu/PycharmProjects/driver_project'
RESOURCES_FOLDER = f'{PROJECT_FOLDER}/resources'


# 2-1657951047490_f=3.1.csv - название файла для которого нет записей с бд в обычных ивентах

def file_params(file_name: str) -> dict:
    name = file_name.replace(".csv", "")

    elements = filter(lambda splitted: "=" in splitted, name.split("_"))
    pairs = map(lambda element: tuple(element.split("=")), elements)
    return dict(pairs)

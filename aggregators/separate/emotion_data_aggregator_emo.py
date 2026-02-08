import concurrent.futures
import re
from datetime import datetime
import os
from abc import ABC, abstractmethod
import psycopg2
import pandas as pd
from fer import FER
from fer import Video
import cv2
import shutil
from tqdm import tqdm
from progress.bar import IncrementalBar

from common.constants import DATA_FOLDER, EMOTIONS, file_params, RESOURCES_FOLDER
from driver_data_process import DriverDataProcess
from common.utils import check_file_existence_by_prefix


from models import build_model
from inference import load_model, TRANSFORM
from PIL import Image
import torch

class EmotionDataAggregator(DriverDataProcess):

    def __init__(self, id: int, source: str, video_folder_path: str):
        self.video_folder_path = video_folder_path
        super().__init__(id, source)

    @abstractmethod
    def aggregate(self):
        raise NotImplementedError("Must override get_traffic_data")


class SeparateEmotionDataAggregator(EmotionDataAggregator):
    RESEARCH_FOLDER = f"{RESOURCES_FOLDER}/correlation_research"

    def __init__(self, id: int, source: str, video_folder_path: str):
        super().__init__(id, source, video_folder_path)
        self.id = id
        self.video_folder_path = video_folder_path
        self.driver_folder = f"{self.RESEARCH_FOLDER}/{self.driver}"
        self.emotion_csv_folder = f"{self.driver_folder}/emotion_data"
        self.file_pattern = re.compile('\d+-(\d+)_.+\.csv')

    def aggregate(self):
        result_name = f"{self.driver_folder}/emotion_data.csv"
        if os.path.isfile(result_name):
            return
        self._write_emotion_data()
        union = self._union()
        union.to_csv(result_name)

    def _write_emotion_data(self):
        error_file_names = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            for root, dirs, file_names in os.walk(self.video_folder_path):
                filtered_filenames = list(filter(lambda name: name.startswith(f"{self.id}-"), file_names))
                pbar = tqdm(total=len(filtered_filenames), unit="files")

                def classify(file_name):
                    if os.path.isdir(f'{self.emotion_csv_folder}') is False:
                        os.mkdir(f'{self.emotion_csv_folder}')
                    try:
                        self._classify_emotion(f'{self.video_folder_path}/{file_name}')
                    except Exception as ex:
                        error_file_names.append(file_name)
                        print(ex)
                    shutil.rmtree('output', ignore_errors=True)
                    pbar.update(1)

                future_to_name = {executor.submit(classify, file_name) : file_name for file_name in filtered_filenames}
                for future in concurrent.futures.as_completed(future_to_name):
                    name = future_to_name[future]
                    # print(f"File {name} processed.")
                pbar.close()
                break
        errors = "\n".join(error_file_names)
        print(f"""Not classified {str(len(errors))} files:\n{errors}""")

    def _union(self):
        dfs = []
        for root, dirs, file_names in os.walk(self.emotion_csv_folder):
            for file_name in file_names:
                df = pd.read_csv(f"{self.emotion_csv_folder}/{file_name}", index_col='index')
                emotion_df = self._prepare_emotion_df(
                    df=df,
                    start=self._parse_timestamp(file_name) // 1000,
                    fps=float(file_params(file_name)["f"])
                )
                dfs.append(emotion_df)

        union = pd.concat(dfs).sort_values('timestamp')
        return union

    def _classify_emotion(self, path):
        name = path.split('.')[-2].split('/')[-1]
        if check_file_existence_by_prefix(f'{self.emotion_csv_folder}', name):
            return
        cap = cv2.VideoCapture(path)
        cap.get(cv2.CAP_PROP_FPS)
        fps = cap.get(cv2.CAP_PROP_FPS)

        result_name = f'{self.emotion_csv_folder}/{name}_f={str(fps)}.csv'

        video = Video(path)
        emotion_detector = FER(mtcnn=True)
        result = video.analyze(emotion_detector, display=False, save_frames=False, save_video=False)
        df = video.to_pandas(result)
        df.to_csv(result_name, index_label='index')

        print(f"Saved file: {result_name}")

    def _prepare_emotion_df(self, df: pd.DataFrame, start: int, fps: float):
        emotions_df = df.copy(deep=True)
        emotions_df['frame'] = emotions_df.index
        emotions_df['timestamp'] = emotions_df.apply(lambda x: start - 10 + int(x['frame'] // fps), axis=1)
        emotions_df = emotions_df[['timestamp'] + EMOTIONS]
        emotions_df = emotions_df.groupby('timestamp').max()
        return emotions_df

    def _parse_timestamp(self, file_name: str) -> int:
        return int(self.file_pattern.match(file_name).group(1))

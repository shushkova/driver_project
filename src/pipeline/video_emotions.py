"""
Шаг 2. Видео -> покадровые вероятности 7 эмоций.

Модель — EMO-AffectNet (Е. Рюмина): ResNet-50, обученная на AffectNet, извлекает признаки лица
(лицо находит RetinaFace), LSTM по окнам из 10 кадров (шаг 5) выдаёт вероятности классов
Neutral, Happiness, Sadness, Surprise, Fear, Disgust, Anger. Код модели не входит в репозиторий:
    git clone https://github.com/ElenaRyumina/EMO-AffectNetModel
    # веса EmoAffectnet/weights_0_66_37_wo_gl.h5 и LSTM/RAVDESS_with_config.h5 — по ссылкам из его README
    pip install -r EMO-AffectNetModel/requirements.txt
Предсказание повторяет run.py из EMO-AffectNetModel; отличия — видео без лиц пропускается,
а к имени файла добавляется частота кадров (нужна шагу 3 для перевода кадров в секунды).

Вход:  VIDEO_DIR/<driver>-<event_ts>.mp4
Выход: EMOTIONS_FRAMES_DIR/<driver>-<event_ts>_f=<fps>.csv (frame, Neutral, ..., Anger)

Запуск из корня репозитория:
    EMO_AFFECTNET_DIR=../EMO-AffectNetModel python -m src.pipeline.video_emotions
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import EMOTIONS_FRAMES_DIR, VIDEO_DIR

EMO_AFFECTNET_DIR = Path(os.environ.get("EMO_AFFECTNET_DIR", "EMO-AffectNetModel")).resolve()
sys.path.insert(0, str(EMO_AFFECTNET_DIR))

import cv2  # noqa: E402
from functions import get_face_areas, sequences  # noqa: E402
from functions.get_models import load_weights_EE, load_weights_LSTM  # noqa: E402

LABEL_MODEL = ['Neutral', 'Happiness', 'Sadness', 'Surprise', 'Fear', 'Disgust', 'Anger']


def video_fps(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


def pred_one_video(path: Path, ee_model, lstm_model, conf: float) -> pd.DataFrame | None:
    detect = get_face_areas.VideoCamera(path_video=str(path), conf=conf)
    dict_face_areas, total_frame = detect.get_frame()
    name_frames = list(dict_face_areas.keys())
    face_areas = list(dict_face_areas.values())
    if not face_areas:
        return None
    features = ee_model(np.stack(face_areas))
    seq_paths, seq_features = sequences.sequences(name_frames, features)
    pred = lstm_model(np.stack(seq_features)).numpy()
    all_pred = []
    all_path = []
    for id, c_p in enumerate(seq_paths):
        c_f = [str(i).zfill(6) for i in range(int(c_p[0]), int(c_p[-1]) + 1)]
        c_pr = [pred[id]] * len(c_f)
        all_pred.extend(c_pr)
        all_path.extend(c_f)
    m_f = [str(i).zfill(6) for i in range(int(all_path[-1]) + 1, total_frame + 1)]
    m_p = [all_pred[-1]] * len(m_f)

    df = pd.DataFrame(data=all_pred + m_p, columns=LABEL_MODEL)
    df['frame'] = all_path + m_f
    df = df[['frame'] + LABEL_MODEL]
    return sequences.df_group(df, LABEL_MODEL)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--conf_d', type=float, default=0.7, help='порог отсева ложных областей лица')
    parser.add_argument('--path_FE_model', type=str,
                        default=str(EMO_AFFECTNET_DIR / 'models/EmoAffectnet/weights_0_66_37_wo_gl.h5'))
    parser.add_argument('--path_LSTM_model', type=str,
                        default=str(EMO_AFFECTNET_DIR / 'models/LSTM/RAVDESS_with_config.h5'))
    args = parser.parse_args()

    ee_model = load_weights_EE(args.path_FE_model)
    lstm_model = load_weights_LSTM(args.path_LSTM_model)
    EMOTIONS_FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    videos = sorted(VIDEO_DIR.glob("*.mp4"))
    for i, path in enumerate(videos, 1):
        if any(EMOTIONS_FRAMES_DIR.glob(f"{path.stem}_f=*.csv")):
            continue
        print(f"{i}/{len(videos)} {path.name}")
        df = pred_one_video(path, ee_model, lstm_model, args.conf_d)
        if df is None:
            print(f"No faces detected in video: {path}")
            continue
        df.to_csv(EMOTIONS_FRAMES_DIR / f"{path.stem}_f={video_fps(path)}.csv", index=False)


if __name__ == "__main__":
    main()

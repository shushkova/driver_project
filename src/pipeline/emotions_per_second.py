"""
Шаг 3. Покадровые вероятности эмоций -> одна запись на секунду.

Клип начинается за 10 с до критического события (event_ts), поэтому секунда кадра —
event_ts // 1000 - 10 + frame // fps. Внутри секунды по каждой эмоции берётся максимум.

Вход:  EMOTIONS_FRAMES_DIR/<driver>-<event_ts>_f=<fps>.csv
Выход: EMOTIONS_SECONDS_DIR/<driver>_<event_ts>.csv (timestamp, anger, ..., neutral)

Запуск из корня репозитория:
    python -m src.pipeline.emotions_per_second
"""
import os
import re

import pandas as pd
from tqdm import tqdm

from config import EMOTIONS_FRAMES_DIR, EMOTIONS_SECONDS_DIR


def main():
    EMOTIONS_SECONDS_DIR.mkdir(parents=True, exist_ok=True)

    for file in tqdm(os.listdir(EMOTIONS_FRAMES_DIR)):
        path = os.path.join(EMOTIONS_FRAMES_DIR, file)

        try:
            df_em = pd.read_csv(path)

            id_timestamp = file.split('_')[0]
            id = int(id_timestamp.split("-")[0])
            timestamp = int(id_timestamp.split("-")[1])
            start = timestamp // 1000

            match = re.search(r'_f=([\d.]+)', file)
            fps = float(match.group(1).rstrip('.'))

            df_em['timestamp'] = df_em.apply(lambda x: start - 10 + int(x['frame'] // fps), axis=1)
            df_em = df_em.rename(columns={'Anger': 'anger', 'Disgust': 'disgust', 'Fear': 'fear', 'Happiness': 'happiness',
                                          'Sadness': 'sadness', 'Surprise': 'surprise', 'Neutral': 'neutral'})

            # Задаем нужные агрегаты
            agg_dict = {'anger': 'max', 'disgust': 'max', 'fear': 'max', 'happiness': 'max', 'sadness': 'max',
                        'surprise': 'max', 'neutral': 'max'}
            # Добавляем остальные колонки как 'first', кроме колонки группировки 'timestamp'
            for col in df_em.columns:
                if col not in agg_dict and col != 'timestamp':
                    agg_dict[col] = 'first'

            # Группировка
            df_em = df_em.groupby('timestamp', as_index=False).agg(agg_dict)

            df_em = df_em.drop('frame', axis=1)

            save_path = os.path.join(EMOTIONS_SECONDS_DIR, f"{id}_{timestamp}.csv")
            df_em.to_csv(save_path, index=False)

        except Exception as e:
            print(f"Ошибка обработки файла {file}: {e}")
            continue


if __name__ == "__main__":
    main()

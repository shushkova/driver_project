"""
Пути к данным и результатам.

Данные (GPS-треки, видео, разметка) не публикуются. Корень данных задаётся
переменной окружения THESIS_DATA_DIR (по умолчанию ./data), результаты пишутся
в THESIS_RESULTS_DIR (по умолчанию ./results). Ожидаемая структура — в README.md.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("THESIS_DATA_DIR", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("THESIS_RESULTS_DIR", ROOT / "results"))

# Глава 2: пайплайн манёвров
RAW_TRIPS_DIR = DATA_DIR / "raw_trips"            # <driver>_<trip_start>.csv — сырые поездки из БД
MANEUVERS_DIR = DATA_DIR / "maneuvers"            # transformed_data/, predicted_data/, result_data/

# Глава 2: оценка границ по ручной разметке
EVAL_DIR = DATA_DIR / "evaluation"
LABELS_PATH = EVAL_DIR / "labeled_maneuvers.csv"
EVAL_RAW_DIR = EVAL_DIR / "raw_data"              # <trip_start>_<driver>.csv
OMEGA_DIR = EVAL_DIR / "omega"                    # <driver>/<trip_start>.csv — ряд gr_z, 1 Гц

# Глава 3: эмоции
VIDEO_DIR = DATA_DIR / "video"                    # <driver>-<event_ts>.mp4, ~20 с вокруг критического события
EMOTIONS_FRAMES_DIR = DATA_DIR / "emotions" / "frames"          # <driver>-<event_ts>_f=<fps>.csv
EMOTIONS_SECONDS_DIR = DATA_DIR / "emotions" / "per_second"     # <driver>_<event_ts>.csv
MERGED_BY_TRIP_DIR = DATA_DIR / "merged" / "by_trip"            # <driver>_<trip_start>.csv
COMBINED_DIR = DATA_DIR / "merged" / "by_trip_combined"         # <driver>.csv — вход главы 3

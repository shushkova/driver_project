# Манёвры и эмоциональные реакции водителя

Код к диссертации. Глава 2 — обнаружение и классификация манёвров (повороты, развороты, торможение,
разгон) только по GNSS-трекам: угловая скорость `gr_z` вычисляется по координатам и сегментируется
методом PELT. Глава 3 — эмоции водителя (вероятности 7 классов по видео лица) до, во время и после манёвров.

Данные (треки, видео, ручная разметка) и результаты не публикуются: это персональные данные водителей.

## Установка

```bash
poetry install          # Python ≥ 3.12
```

Для шага 2 (эмоции по видео) нужна модель EMO-AffectNet Е. Рюминой — отдельно, со своими зависимостями:
```bash
git clone https://github.com/ElenaRyumina/EMO-AffectNetModel   # веса — по ссылкам из его README
pip install -r EMO-AffectNetModel/requirements.txt
```

## Структура

```
config.py                  пути к данным (THESIS_DATA_DIR) и результатам (THESIS_RESULTS_DIR)
src/maneuvers/             ряд gr_z, PELT (pelt_maneuvers — текущий метод), скользящие окна, типы манёвров
  ruptures/                исходный вариант PELT — базовый в сравнении
  angles/                  углы поворота через кватернионы
src/pipeline/              пайплайн данных (шаги 1–4) и статистика набора
src/emotions/              фазы манёвров, фон, Δ эмоций
experiments/ch2_metrics/   метрики обнаружения манёвров по ручной разметке
experiments/ch3_emotions/  эмоции по фазам и кластеризация реакций
```

## Запуск

Все команды — из корня репозитория.

| Шаг | Команда | Вход → выход (в `THESIS_DATA_DIR`) |
|---|---|---|
| 1. Манёвры | `python -m src.pipeline.detect_maneuvers` | `raw_trips/` → `maneuvers/result_data/` |
| 2. Эмоции по видео | `EMO_AFFECTNET_DIR=… python -m src.pipeline.video_emotions` | `video/` → `emotions/frames/` |
| 3. Эмоции по секундам | `python -m src.pipeline.emotions_per_second` | `emotions/frames/` → `emotions/per_second/` |
| 4. Склейка | `python -m src.pipeline.merge_emotions` | → `merged/by_trip_combined/<driver>.csv` |
| Статистика набора | `python -m src.pipeline.dataset_stats` | |

Глава 2, метрики (вход — `evaluation/`: `labeled_maneuvers.csv` и сырые поездки `raw_data/`):
```bash
python experiments/ch2_metrics/build_omega_series.py   # ряд gr_z для размеченных поездок
python experiments/ch2_metrics/final_comparison.py     # PELT против окон: F1, CV, бутстреп, F1 по IoU
python experiments/ch2_metrics/window_level_f1.py      # оконная оценка F1 по классам
```

Глава 3 (вход — `merged/by_trip_combined/`):
```bash
python experiments/ch3_emotions/run_phases.py          # Δ эмоций по фазам, ~1 мин
python experiments/ch3_emotions/cluster_reactions.py   # кластеризация реакций, после run_phases
```

Результаты пишутся в `results/ch2/…` и `results/ch3/…`. Во всех случайных процедурах seed = 42.

## Формат входных данных

- `raw_trips/<driver>_<trip_start>.csv` — `index, latitude, longitude, speed` (км/ч), `datetime` (мс);
- `video/<driver>-<event_ts>.mp4` — клип ~20 с вокруг критического события (с 10 с до события);
- `evaluation/labeled_maneuvers.csv` — `maneuver_type, trip_start, maneuver_start, maneuver_end, driver_id`.

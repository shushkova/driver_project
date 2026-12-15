"""
Общее для детекторов манёвров (PELT и скользящие окна): тип манёвра и формат
выходного CSV.

1. Тип по углу поворота сегмента, геометрические пороги: <45° — не манёвр,
   45-135° — поворот, >=135° — разворот. Пороги calculate_maneuver_type
   (src/maneuvers/ruptures/calculate.py) не соответствуют реальным углам
   поворотов (правый поворот ограничен -80°, левый 40-80°, 80-95° не попадает
   ни в один класс) — см. experiments/compare_ruptures/hypothesis_tests/
   h9_geometric_types/results/FINDINGS.md.
2. Сегменты, которые по углу оказались 'no maneuver', дополнительно режутся по
   продольному ускорению на 'braking' / 'acceleration' / 'no maneuver'.
   Продольное ускорение — производная скорости (speed, км/ч), а не ac_xy:
   ac_xy — модуль, он не отличает торможение от разгона, и по GPS он почти
   чистый шум (корреляция с |dv/dt| ≈ 0). Пороги выбраны по данным
   эксперимента (~30 событий каждого типа в час на участках без поворотов,
   ловят ~60% торможений перед размеченными поворотами) — см. EXPERIMENT_LOG.md.
"""
import numpy as np
import pandas as pd

MIN_TURN_ANGLE = 45.0
MIN_U_TURN_ANGLE = 135.0
MIN_DURATION_SEC = 2.5

LONG_ACCEL_THRESHOLD = 1.0     # м/с², |dv/dt| (сглаженное) для торможения/разгона
SPEED_EVENT_MIN_DURATION = 3    # отсчётов (= секунд при 1 Гц) подряд выше порога
SPEED_EVENT_MIN_DELTA_KMH = 10  # минимальное изменение скорости за событие
LONG_ACCEL_SMOOTH = 3           # окно сглаживания dv/dt, отсчётов

METRICS_COLUMNS = ['maneuver', 'color', 'angel', 'segments_angles', 'duration', 'point1', 'point2']


def classify_maneuver(angel: float, duration: float) -> str:
    """Тип манёвра по полному углу поворота (знак: >0 — влево, <0 — вправо)."""
    if duration < MIN_DURATION_SEC or abs(angel) < MIN_TURN_ANGLE:
        return 'no maneuver'
    side = 'left' if angel > 0 else 'right'
    return side if abs(angel) < MIN_U_TURN_ANGLE else f'total {side}'


def longitudinal_acceleration(speed_kmh: np.ndarray, t_sec: np.ndarray) -> np.ndarray:
    """Продольное ускорение dv/dt, м/с², сглаженное скользящим средним."""
    v = speed_kmh / 3.6
    dt = np.diff(t_sec, prepend=t_sec[0] - 1)
    a = np.diff(v, prepend=v[0]) / np.where(dt > 0, dt, 1)
    return pd.Series(a).rolling(LONG_ACCEL_SMOOTH, center=True, min_periods=1).mean().to_numpy()


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def refine_by_speed(segments: list[tuple[int, int, str]], speed_kmh: np.ndarray,
                    accel: np.ndarray) -> list[tuple[int, int, str]]:
    """
    Режет сегменты 'no maneuver' на 'braking' / 'acceleration' / 'no maneuver'.
    segments — разбиение поездки (start, end, тип), концы включительно;
    результат — тоже разбиение без пропусков и пересечений.
    """
    out = []
    for p1, p2, kind in segments:
        if kind != 'no maneuver':
            out.append((p1, p2, kind))
            continue
        events = []
        for name, mask in (('braking', accel[p1:p2 + 1] <= -LONG_ACCEL_THRESHOLD),
                           ('acceleration', accel[p1:p2 + 1] >= LONG_ACCEL_THRESHOLD)):
            for i, j in _runs(mask):
                a, b = p1 + i, p1 + j
                if b - a + 1 >= SPEED_EVENT_MIN_DURATION and abs(speed_kmh[b] - speed_kmh[a]) >= SPEED_EVENT_MIN_DELTA_KMH:
                    events.append((a, b, name))
        cursor = p1
        for a, b, name in sorted(events):
            if a > cursor:
                out.append((cursor, a - 1, 'no maneuver'))
            out.append((a, b, name))
            cursor = b + 1
        if cursor <= p2:
            out.append((cursor, p2, 'no maneuver'))
    return out

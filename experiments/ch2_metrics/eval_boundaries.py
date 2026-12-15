"""
Сравнение трёх методов поиска границ маневров на одном и том же ряде ω (gr_z):
PELT (основной метод), скользящие окна, пороговый метод.

Код основного метода не переписываем — импортируем функции из
src.maneuvers.ruptures.calculate (calculate_change_points, get_metrics,
calculate_maneuver_type) и src.maneuvers.ruptures.starter (clear_data).
Договорённость с пользователем: "основной метод" — это calculate.py/starter.py
(pen=4, min_size=6, model=rbf). PELT здесь вызывается ровно как в
starter.run_single: ряд gr_z сначала клиппится в [-100, 100] через
starter.clear_data, затем уже считаются change points — без агрегации по
секундам (groupby), которая есть только в альтернативной реализации
ruptures_calc/ruptures_calc.py (её мы не используем).

Ряд ω для каждой поездки уже посчитан build_omega_series.py и лежит в
OMEGA_DIR/<driver_id>/<trip_start>.csv (config.py)
(colonka gr_z, datetime в мс, 1 строка = 1 секунда — так посчитан
TripManeuverDataAggregator() с дефолтным step_ms=1000).

Допущение (из-за этого 1 Гц): длина окна W и шаг s скользящих окон, а также
минимальная длительность N порогового метода заданы в СЕКУНДАХ и округляются
до ближайшего целого числа отсчётов (1 отсчёт = 1 секунда).

Оценка только на "известных" участках поездки: разметка покрывает лишь малую долю реального времени
каждой поездки (0.02-1.3 манёвра/мин, часто меньше одного манёвра на
десятки минут езды) — значит, в неразмеченной части почти наверняка есть
реальные, просто не внесённые в разметку манёвры. Любая находка метода там
раньше считалась ложной (FP), хотя мы о ней ничего не знаем. Поэтому:
  - находки, не пересекающиеся ВООБЩЕ ни с одним размеченным окном
    (ни целевым манёвром, ни line_change) в той же поездке, отбрасываются —
    не TP, не FP, они просто вне зоны, по которой у нас есть разметка;
  - left_line_change/right_line_change больше не исключаются из разметки,
    а используются как "известно, что здесь НЕ целевой манёвр" (type_norm=
    "no maneuver"): это тоже просмотренный участок, так что находка внутри
    такого окна, не подтверждённая whatsoever как целевой манёвр, считается
    честным FP (а не выбрасывается, в отличие от полностью неизвестных
    участков).
Recall/FN считаются только по целевым манёврам (is_target=True) — line_change
окна в них не участвуют, они только сужают множество засчитываемых находок.
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.maneuvers.ruptures.calculate import calculate_change_points, get_metrics, calculate_maneuver_type
from src.maneuvers.ruptures.starter import clear_data

from config import LABELS_PATH, OMEGA_DIR  # noqa: E402

LINE_CHANGE_TYPES = {"left_line_change", "right_line_change"}
TYPE_MAP = {
    "turn_right": "right",
    "turn_left": "left",
    "левый разворот": "total left",
    "правый разворот": "total right",
    "left_line_change": "no maneuver",
    "right_line_change": "no maneuver",
}

DEFAULT_PELT_PARAMS = {"pen": 4, "min_size": 6}
DEFAULT_WINDOW_PARAMS = {"W": 6, "s": 1, "angle_threshold": 25.0}
DEFAULT_THRESHOLD_PARAMS = {"omega_threshold": 10.0, "min_duration_sec": 2.5}

SEED = 42


@dataclass
class Detection:
    record_id: str
    t_start: int  # ms
    t_end: int  # ms


@dataclass
class Trip:
    driver_id: int
    trip_start: int
    record_id: str
    datetime_ms: np.ndarray  # шкала времени ряда (мс)
    gr_z: np.ndarray


# --------------------------------------------------------------------------
# Загрузка данных
# --------------------------------------------------------------------------

def load_labels() -> pd.DataFrame:
    """
    Возвращает ПОЛНУЮ разметку: целевые манёвры (is_target=True) и
    left_line_change/right_line_change как "known"-окна с is_target=False,
    type_norm="no maneuver" (используются только для known-segment фильтра
    находок и FP, не для recall/FN — см. target_only()).
    """
    df = pd.read_csv(LABELS_PATH)
    df = df[df["maneuver_end"] > df["maneuver_start"]].copy()  # бракованная строка
    df["record_id"] = df["driver_id"].astype(str) + "_" + df["trip_start"].astype(str)
    df["type_norm"] = df["maneuver_type"].map(TYPE_MAP).fillna(df["maneuver_type"])
    df["is_target"] = ~df["maneuver_type"].isin(LINE_CHANGE_TYPES)
    return df.reset_index(drop=True)


def target_only(labels: pd.DataFrame) -> pd.DataFrame:
    """Только целевые манёвры — для recall/FN/bootstrap/Wilcoxon/отчётов."""
    return labels[labels["is_target"]]


def load_trips(labels: pd.DataFrame) -> dict[str, Trip]:
    trips = {}
    pairs = labels[["driver_id", "trip_start"]].drop_duplicates()
    for _, row in pairs.iterrows():
        driver_id, trip_start = int(row["driver_id"]), int(row["trip_start"])
        record_id = f"{driver_id}_{trip_start}"
        path = OMEGA_DIR / str(driver_id) / f"{trip_start}.csv"
        if not path.exists():
            continue  # нет посчитанного ряда ω для этой поездки (см. trips_log.csv)
        df = pd.read_csv(path)
        trips[record_id] = Trip(
            driver_id=driver_id,
            trip_start=trip_start,
            record_id=record_id,
            datetime_ms=df["datetime"].to_numpy(),
            gr_z=df["gr_z"].to_numpy(),
        )
    return trips


# --------------------------------------------------------------------------
# Метод 1: PELT (основной метод)
# --------------------------------------------------------------------------

def pelt_detect(trip: Trip, params: dict = DEFAULT_PELT_PARAMS) -> list[Detection]:
    # Ровно как starter.run_single: клиппинг gr_z в [-100, 100] перед PELT.
    clipped = clear_data(pd.DataFrame({"gr_z": trip.gr_z}), "gr_z")["gr_z"].to_numpy()

    change_points = calculate_change_points(clipped, params)
    metrics = get_metrics(clipped, change_points)

    detections = []
    n = len(clipped)
    for m in metrics:
        maneuver_type = calculate_maneuver_type(angel=m.angel, duration=m.duration)
        if maneuver_type == "no maneuver":
            continue
        end_idx = min(m.end, n - 1)
        detections.append(Detection(trip.record_id, int(trip.datetime_ms[m.start]), int(trip.datetime_ms[end_idx])))
    return detections


# --------------------------------------------------------------------------
# Метод 2: скользящие окна фиксированной длины
# --------------------------------------------------------------------------

def _merge_index_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Склеивает подряд идущие/пересекающиеся интервалы индексов [start, end)."""
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def sliding_window_detect(trip: Trip, params: dict = DEFAULT_WINDOW_PARAMS) -> list[Detection]:
    W = max(1, round(params["W"]))
    s = max(1, round(params["s"]))
    angle_threshold = params["angle_threshold"]

    gyro = trip.gr_z
    n = len(gyro)
    flagged = []
    for start in range(0, max(1, n - W + 1), s):
        end = min(start + W, n)
        angle = float(np.sum(gyro[start:end]))  # 1 отсчёт = 1 с => Σω·Δt = Σω
        if abs(angle) > angle_threshold:
            flagged.append((start, end))

    merged = _merge_index_intervals(flagged)

    detections = []
    for start, end in merged:
        end_idx = min(end, n - 1)
        detections.append(Detection(trip.record_id, int(trip.datetime_ms[start]), int(trip.datetime_ms[end_idx])))
    return detections


# --------------------------------------------------------------------------
# Метод 3: пороговый
# --------------------------------------------------------------------------

def threshold_detect(trip: Trip, params: dict = DEFAULT_THRESHOLD_PARAMS) -> list[Detection]:
    omega_threshold = params["omega_threshold"]
    min_duration_sec = params["min_duration_sec"]

    gyro = trip.gr_z
    n = len(gyro)
    above = np.abs(gyro) > omega_threshold

    detections = []
    i = 0
    while i < n:
        if above[i]:
            j = i
            while j < n and above[j]:
                j += 1
            # j — первый индекс ПОСЛЕ участка; участок [i, j-1]
            duration_sec = (trip.datetime_ms[j - 1] - trip.datetime_ms[i]) / 1000.0
            if duration_sec >= min_duration_sec:
                detections.append(Detection(trip.record_id, int(trip.datetime_ms[i]), int(trip.datetime_ms[j - 1])))
            i = j
        else:
            i += 1
    return detections


METHODS: dict[str, Callable[[Trip, dict], list[Detection]]] = {
    "pelt": pelt_detect,
    "window": sliding_window_detect,
    "threshold": threshold_detect,
}

DEFAULT_PARAMS = {
    "pelt": DEFAULT_PELT_PARAMS,
    "window": DEFAULT_WINDOW_PARAMS,
    "threshold": DEFAULT_THRESHOLD_PARAMS,
}


def run_method(method: str, trips: dict[str, Trip], params: dict) -> list[Detection]:
    detect_fn = METHODS[method]
    all_detections = []
    for trip in trips.values():
        all_detections.extend(detect_fn(trip, params))
    return all_detections


def filter_to_known_segments(detections: list[Detection], labels: pd.DataFrame) -> list[Detection]:
    """
    Оставляет только находки, пересекающиеся хоть каким-то отрезком с разметкой
    (целевой манёвр ИЛИ line_change/"no maneuver") в той же поездке — то есть с
    участком, который реально просмотрели при разметке. Остальное отбрасывается:
    не TP, не FP — мы просто не знаем, что там на самом деле. `labels` должен
    содержать ВСЕ строки (is_target True и False), иначе known-окна от
    line_change не будут учтены.
    """
    windows_by_record: dict[str, list[tuple[int, int]]] = {}
    for rid, group in labels.groupby("record_id"):
        windows_by_record[rid] = list(zip(group["maneuver_start"], group["maneuver_end"]))

    kept = []
    for d in detections:
        windows = windows_by_record.get(d.record_id, [])
        if any(d.t_start < w_end and w_start < d.t_end for w_start, w_end in windows):
            kept.append(d)
    return kept


# --------------------------------------------------------------------------
# Шаг 2: сопоставление с разметкой (IoU по времени, жадно по убыванию IoU,
# один-к-одному внутри каждой записи)
# --------------------------------------------------------------------------

def _iou(a_start, a_end, b_start, b_end) -> float:
    inter = min(a_end, b_end) - max(a_start, b_start)
    if inter <= 0:
        return 0.0
    union = max(a_end, b_end) - min(a_start, b_start)
    if union <= 0:
        return 0.0
    return inter / union


@dataclass
class MatchResult:
    matched: list[dict] = field(default_factory=list)  # {gt_idx, det, iou}
    fn_gt_idx: list[int] = field(default_factory=list)
    fp_detections: list[Detection] = field(default_factory=list)


def match_detections(labels: pd.DataFrame, detections: list[Detection], iou_threshold: float = 0.5) -> MatchResult:
    result = MatchResult()
    det_by_record: dict[str, list[Detection]] = {}
    for d in detections:
        det_by_record.setdefault(d.record_id, []).append(d)

    used_gt = set()
    used_det_ids = set()

    for record_id, group in labels.groupby("record_id"):
        record_dets = det_by_record.get(record_id, [])
        candidates = []
        for gt_idx, gt in group.iterrows():
            for det_i, det in enumerate(record_dets):
                iou = _iou(gt["maneuver_start"], gt["maneuver_end"], det.t_start, det.t_end)
                if iou >= iou_threshold:
                    candidates.append((iou, gt_idx, record_id, det_i))
        candidates.sort(key=lambda x: x[0], reverse=True)

        for iou, gt_idx, rid, det_i in candidates:
            det_key = (rid, det_i)
            if gt_idx in used_gt or det_key in used_det_ids:
                continue
            used_gt.add(gt_idx)
            used_det_ids.add(det_key)
            result.matched.append({"gt_idx": gt_idx, "det": record_dets[det_i], "iou": iou})

        for gt_idx in group.index:
            if gt_idx not in used_gt:
                result.fn_gt_idx.append(gt_idx)
        for det_i, det in enumerate(record_dets):
            if (record_id, det_i) not in used_det_ids:
                result.fp_detections.append(det)

    return result


# --------------------------------------------------------------------------
# Шаг 3: метрики
# --------------------------------------------------------------------------

def compute_metrics(labels: pd.DataFrame, match: MatchResult) -> dict:
    tp = len(match.matched)
    fp = len(match.fp_detections)
    fn = len(match.fn_gt_idx)

    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else float("nan")

    start_errs, end_errs = [], []
    both_within_1s, both_within_2s = 0, 0
    for m in match.matched:
        gt = labels.loc[m["gt_idx"]]
        det = m["det"]
        d_start = abs(det.t_start - gt["maneuver_start"]) / 1000.0
        d_end = abs(det.t_end - gt["maneuver_end"]) / 1000.0
        start_errs.append(d_start)
        end_errs.append(d_end)
        if d_start <= 1.0 and d_end <= 1.0:
            both_within_1s += 1
        if d_start <= 2.0 and d_end <= 2.0:
            both_within_2s += 1

    n_labels = len(labels)
    return {
        "n_labels": n_labels,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "start_err_mean": np.mean(start_errs) if start_errs else float("nan"),
        "start_err_median": np.median(start_errs) if start_errs else float("nan"),
        "end_err_mean": np.mean(end_errs) if end_errs else float("nan"),
        "end_err_median": np.median(end_errs) if end_errs else float("nan"),
        "frac_within_1s": both_within_1s / n_labels if n_labels else float("nan"),
        "frac_within_2s": both_within_2s / n_labels if n_labels else float("nan"),
        "frac_correctly_extracted": both_within_1s / n_labels if n_labels else float("nan"),
        "start_errs": start_errs,
        "end_errs": end_errs,
    }


def evaluate_method(method: str, labels: pd.DataFrame, trips: dict[str, Trip], params: dict,
                     iou_threshold: float = 0.5) -> dict:
    """`labels` — ПОЛНАЯ разметка (is_target True/False), см. load_labels()."""
    detections = run_method(method, trips, params)
    detections = filter_to_known_segments(detections, labels)
    tgt = target_only(labels)
    match = match_detections(tgt, detections, iou_threshold)
    return compute_metrics(tgt, match)


# --------------------------------------------------------------------------
# Шаг 4.1: фиксированные параметры — таблица чувствительности
# --------------------------------------------------------------------------

PELT_GRID = [{"pen": pen, "min_size": ms} for pen in (2, 3, 4, 6, 8) for ms in (4, 6, 8, 10)]
WINDOW_GRID_FIXED = [{"W": w, "s": 1, "angle_threshold": 25.0} for w in (4, 6, 8, 10)]
THRESHOLD_GRID = [{"omega_threshold": om, "min_duration_sec": md}
                   for om in (5, 10, 15, 20, 25, 30) for md in (1.5, 2.5, 3.5)]

GRIDS = {"pelt": PELT_GRID, "window": WINDOW_GRID_FIXED, "threshold": THRESHOLD_GRID}


def sensitivity_table(labels: pd.DataFrame, trips: dict[str, Trip]) -> pd.DataFrame:
    rows = []
    for method, grid in GRIDS.items():
        for params in grid:
            m = evaluate_method(method, labels, trips, params)
            row = {"method": method, **params,
                   "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                   "start_err_median": m["start_err_median"], "end_err_median": m["end_err_median"],
                   "frac_within_1s": m["frac_within_1s"], "frac_within_2s": m["frac_within_2s"],
                   "tp": m["tp"], "fp": m["fp"], "fn": m["fn"]}
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Шаг 4.2: перекрёстная проверка (5 частей, разбиение по поездкам)
# --------------------------------------------------------------------------

def make_folds(record_ids: list[str], n_folds: int = 5, seed: int = SEED) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    ids = list(record_ids)
    rng.shuffle(ids)
    return [ids[i::n_folds] for i in range(n_folds)]


def _subset(labels: pd.DataFrame, trips: dict[str, Trip], record_ids: set[str]):
    sub_labels = labels[labels["record_id"].isin(record_ids)]
    sub_trips = {k: v for k, v in trips.items() if k in record_ids}
    return sub_labels, sub_trips


def cross_validate(labels: pd.DataFrame, trips: dict[str, Trip], n_folds: int = 5, seed: int = SEED):
    """
    Возвращает (summary_df, params_log_df, pooled_match_by_method).
    pooled_match_by_method[method] — MatchResult, объединённый по всем 5 тестовым
    частям (каждая запись побывала в тесте ровно один раз, так что это честный
    результат на полном наборе).
    """
    # Включаем и записи без посчитанного ω (есть разметка, но trips их не содержит) —
    # иначе их манёвры не попадают ни в один фолд и молча выпадают из fn/recall.
    record_ids = sorted(set(trips.keys()) | set(labels["record_id"].unique()))
    folds = make_folds(record_ids, n_folds, seed)

    all_summary = []
    chosen_params_log = []
    pooled_match_by_method: dict[str, MatchResult] = {}

    for method, grid in GRIDS.items():
        pooled = MatchResult()

        for fold_i in range(n_folds):
            test_ids = set(folds[fold_i])
            train_ids = set(record_ids) - test_ids

            train_labels, train_trips = _subset(labels, trips, train_ids)
            test_labels, test_trips = _subset(labels, trips, test_ids)

            best_params, best_f1 = grid[0], -1.0
            for params in grid:
                m = evaluate_method(method, train_labels, train_trips, params)
                f1 = m["f1"] if not np.isnan(m["f1"]) else -1.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_params = params

            test_dets = run_method(method, test_trips, best_params)
            test_dets = filter_to_known_segments(test_dets, test_labels)
            test_match = match_detections(target_only(test_labels), test_dets, 0.5)

            pooled.matched.extend(test_match.matched)
            pooled.fp_detections.extend(test_match.fp_detections)
            pooled.fn_gt_idx.extend(test_match.fn_gt_idx)

            chosen_params_log.append({"method": method, "fold": fold_i, **best_params, "train_f1": best_f1})

        pooled_match_by_method[method] = pooled
        m = compute_metrics(target_only(labels), pooled)
        all_summary.append({
            "method": method, "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
            "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
            "start_err_mean": m["start_err_mean"], "start_err_median": m["start_err_median"],
            "end_err_mean": m["end_err_mean"], "end_err_median": m["end_err_median"],
            "frac_within_1s": m["frac_within_1s"], "frac_within_2s": m["frac_within_2s"],
        })

    return pd.DataFrame(all_summary), pd.DataFrame(chosen_params_log), pooled_match_by_method


# --------------------------------------------------------------------------
# Шаг 5: бутстреп и критерий Уилкоксона
# --------------------------------------------------------------------------

def bootstrap_metrics(labels: pd.DataFrame, match: MatchResult, n_boot: int = 1000, seed: int = SEED) -> dict:
    """
    Бутстреп ПО МАНЁВРАМ (по заданию): ресемплируются с возвращением размеченные
    манёвры (единицы — именно манёвры разметки, каждый либо TP, либо FN); tp/fn
    пересчитываются из ресэмпла. Найденные-но-несопоставленные находки (FP) не
    являются разметочными манёврами и у них нет признака для ресэмплинга по
    манёврам, поэтому их число берётся фиксированным (наблюдаемым) — варьируется
    только числитель precision/F1 через tp. Ошибки границ бутстрепятся отдельно,
    по пулу сопоставленных (TP) пар.
    """
    rng = np.random.default_rng(seed)

    gt_is_tp = np.zeros(len(labels), dtype=bool)
    index_pos = {idx: i for i, idx in enumerate(labels.index)}
    for m in match.matched:
        gt_is_tp[index_pos[m["gt_idx"]]] = True

    n_gt = len(labels)
    n_fp = len(match.fp_detections)

    boundary_pairs = [(abs(m["det"].t_start - labels.loc[m["gt_idx"], "maneuver_start"]) / 1000.0,
                       abs(m["det"].t_end - labels.loc[m["gt_idx"], "maneuver_end"]) / 1000.0)
                      for m in match.matched]

    precisions, recalls, f1s, mean_errs = [], [], [], []
    for _ in range(n_boot):
        gt_sample_idx = rng.integers(0, n_gt, size=n_gt) if n_gt > 0 else np.array([], dtype=int)
        tp = int(gt_is_tp[gt_sample_idx].sum()) if n_gt > 0 else 0
        fn = len(gt_sample_idx) - tp
        fp = n_fp  # см. докстринг: FP не ресэмплируются по манёврам, берём наблюдаемое число

        precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else float("nan")
        precisions.append(precision); recalls.append(recall); f1s.append(f1)

        if boundary_pairs:
            idx = rng.integers(0, len(boundary_pairs), size=len(boundary_pairs))
            errs = [(boundary_pairs[i][0] + boundary_pairs[i][1]) / 2 for i in idx]
            mean_errs.append(np.mean(errs))

    def ci(values):
        values = [v for v in values if not (isinstance(v, float) and np.isnan(v))]
        if not values:
            return (float("nan"), float("nan"))
        return (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))

    return {
        "precision_ci": ci(precisions), "recall_ci": ci(recalls), "f1_ci": ci(f1s),
        "mean_boundary_err_ci": ci(mean_errs),
    }


def wilcoxon_boundary_errors(labels: pd.DataFrame, match_a: MatchResult, match_b: MatchResult):
    from scipy.stats import wilcoxon

    err_a = {}
    for m in match_a.matched:
        gt = labels.loc[m["gt_idx"]]
        d = m["det"]
        err_a[m["gt_idx"]] = (abs(d.t_start - gt["maneuver_start"]) + abs(d.t_end - gt["maneuver_end"])) / 2000.0

    err_b = {}
    for m in match_b.matched:
        gt = labels.loc[m["gt_idx"]]
        d = m["det"]
        err_b[m["gt_idx"]] = (abs(d.t_start - gt["maneuver_start"]) + abs(d.t_end - gt["maneuver_end"])) / 2000.0

    common = sorted(set(err_a) & set(err_b))
    if len(common) < 2:
        return {"n_pairs": len(common), "p_value": float("nan")}

    xa = [err_a[i] for i in common]
    xb = [err_b[i] for i in common]
    try:
        stat, p = wilcoxon(xa, xb)
    except ValueError:
        stat, p = float("nan"), float("nan")
    return {"n_pairs": len(common), "statistic": float(stat), "p_value": float(p)}


if __name__ == "__main__":
    labels = load_labels()
    trips = load_trips(labels)
    print(f"Поездок с рядом ω: {len(trips)}")
    print(f"Целевых манёвров (после фильтров): {len(target_only(labels))}")
    print(f"Known-окон 'no maneuver' (line_change): {(~labels['is_target']).sum()}")
    print()
    for name in METHODS:
        metrics = evaluate_method(name, labels, trips, DEFAULT_PARAMS[name])
        print(f"{name}: precision={metrics['precision']:.3f} recall={metrics['recall']:.3f} "
              f"f1={metrics['f1']:.3f} tp={metrics['tp']} fp={metrics['fp']} fn={metrics['fn']} "
              f"start_err_med={metrics['start_err_median']:.2f}s end_err_med={metrics['end_err_median']:.2f}s "
              f"within_1s={metrics['frac_within_1s']:.2f}")

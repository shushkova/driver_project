"""
Детекторы и процедура оценки для финального сравнения (final_comparison.py).

  make_pelt(clip, classifier, speed_shift, angle_on) — PELT (rbf, min_size=6) по gr_z:
      clip="hard" — жёсткий клип в [-100, 100] (как в исходном методе, starter.clear_data),
      clip="soft" — мягкий клип 100·tanh(x/100) (как в текущем методе, pelt_maneuvers);
      classifier — пороги типа манёвра: OLD (calculate_maneuver_type исходного метода)
      или GEOM (геометрические пороги, src.maneuvers.maneuver_types);
      speed_shift — расширение границ до начала торможения / конца разгона по скорости
      (не дальше mb с назад и mf с вперёд), как устроена ручная разметка;
  make_window(classifier) — фиксированные окна W с, шаг 1 с, порог |Σω| > 25°, слияние пересечений;
  cross_validate_generic — 5-fold CV по поездкам, параметры подбираются по F1 на train.

Тип каждой найденной области запоминается в _TYPES для оценки точности типа.
"""
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import ruptures as rpt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval_boundaries import (  # noqa: E402
    SEED, Trip, Detection, MatchResult, OMEGA_DIR,
    target_only, filter_to_known_segments, match_detections, compute_metrics,
    make_folds, _subset, _merge_index_intervals,
)
from src.maneuvers.maneuver_types import classify_maneuver  # noqa: E402
from src.maneuvers.ruptures.calculate import calculate_maneuver_type  # noqa: E402
from src.maneuvers.ruptures.starter import clear_data  # noqa: E402

OLD = lambda angle, duration: calculate_maneuver_type(angel=angle, duration=duration)
GEOM = classify_maneuver

_TYPES: dict = {}   # (record_id, t_start, t_end) -> тип
_CP: dict = {}
_SPEED: dict = {}


def clip_gr_z(gr_z: np.ndarray) -> np.ndarray:
    """Ровно starter.clear_data, но на numpy-массиве."""
    return clear_data(pd.DataFrame({"gr_z": gr_z}), "gr_z")["gr_z"].to_numpy()


def _soft(gr_z):
    return 100.0 * np.tanh(gr_z / 100.0)


def _speed(trip):
    if trip.record_id not in _SPEED:
        _SPEED[trip.record_id] = pd.read_csv(
            OMEGA_DIR / str(trip.driver_id) / f"{trip.trip_start}.csv")["speed"].to_numpy()
    return _SPEED[trip.record_id]


def _emit(trip, a, b, typ):
    d = Detection(trip.record_id, int(trip.datetime_ms[a]), int(trip.datetime_ms[b]))
    _TYPES[(d.record_id, d.t_start, d.t_end)] = typ
    return d


def _pelt_segments(trip, clip, pen):
    key = (trip.record_id, clip, pen)
    if key not in _CP:
        g = clip_gr_z(trip.gr_z) if clip == "hard" else _soft(trip.gr_z)
        cps = rpt.Pelt(model="rbf", min_size=6).fit(g).predict(pen=pen)
        n = len(g)
        segs = [(p1, p2) for p1, p2 in zip([0] + [p + 1 for p in cps], cps + [n]) if p1 < p2]
        _CP[key] = (g, segs)
    return _CP[key]


def make_pelt(clip, classifier, speed_shift=False, angle_on="core"):
    def detect(trip, p):
        g, segs = _pelt_segments(trip, clip, p["pen"])
        n = len(g)
        v = _speed(trip) if speed_shift else None
        out = []
        for p1, p2 in segs:
            core_angle = float(np.sum(g[p1:p2]))       # как get_metrics: сумма по [p1, p2)
            if classifier(core_angle, p2 - p1) == "no maneuver" and angle_on == "core":
                continue
            a, b = p1, min(p2, n - 1)
            if speed_shift:
                s, e = a, b
                while a > 0 and s - a < p["mb"] and v[a - 1] >= v[a]:
                    a -= 1
                while b < n - 1 and b - e < p["mf"] and v[b + 1] >= v[b]:
                    b += 1
            angle = core_angle if angle_on == "core" else float(np.sum(g[a:b + 1]))
            typ = classifier(angle, b - a)
            if typ == "no maneuver":
                continue
            out.append(_emit(trip, a, b, typ))
        return out
    return detect


def make_window(classifier):
    def detect(trip, p):
        g, n, W = trip.gr_z, len(trip.gr_z), p["W"]
        csum = np.concatenate([[0.0], np.cumsum(g)])
        fl = [(s, min(s + W, n)) for s in range(0, max(1, n - W + 1)) if abs(csum[min(s + W, n)] - csum[s]) > 25.0]
        out = []
        for s, e in _merge_index_intervals(fl):
            e = min(e, n - 1)
            typ = classifier(float(g[s:e + 1].sum()), e - s)
            if typ != "no maneuver":
                out.append(_emit(trip, s, e, typ))
        return out
    return detect


DetectFn = Callable[[Trip, dict], list[Detection]]


def evaluate_detector(detect_fn: DetectFn, labels: pd.DataFrame, trips: dict, params: dict,
                       iou_threshold: float = 0.5):
    detections = []
    for trip in trips.values():
        detections.extend(detect_fn(trip, params))
    detections = filter_to_known_segments(detections, labels)
    tgt = target_only(labels)
    match = match_detections(tgt, detections, iou_threshold)
    return compute_metrics(tgt, match), match


def cross_validate_generic(detect_fn: DetectFn, grid: list[dict], labels: pd.DataFrame, trips: dict,
                            n_folds: int = 5, seed: int = SEED):
    record_ids = sorted(set(trips.keys()) | set(labels["record_id"].unique()))
    folds = make_folds(record_ids, n_folds, seed)

    pooled = MatchResult()
    params_log = []

    for fold_i in range(n_folds):
        test_ids = set(folds[fold_i])
        train_ids = set(record_ids) - test_ids

        train_labels, train_trips = _subset(labels, trips, train_ids)
        test_labels, test_trips = _subset(labels, trips, test_ids)

        best_params, best_f1 = grid[0], -1.0
        for params in grid:
            m, _ = evaluate_detector(detect_fn, train_labels, train_trips, params)
            f1 = m["f1"] if not np.isnan(m["f1"]) else -1.0
            if f1 > best_f1:
                best_f1 = f1
                best_params = params

        test_dets = []
        for trip in test_trips.values():
            test_dets.extend(detect_fn(trip, best_params))
        test_dets = filter_to_known_segments(test_dets, test_labels)
        test_match = match_detections(target_only(test_labels), test_dets, 0.5)

        pooled.matched.extend(test_match.matched)
        pooled.fp_detections.extend(test_match.fp_detections)
        pooled.fn_gt_idx.extend(test_match.fn_gt_idx)
        params_log.append({"fold": fold_i, **best_params, "train_f1": best_f1})

    m = compute_metrics(target_only(labels), pooled)
    summary = {
        "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
        "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
        "start_err_mean": m["start_err_mean"], "start_err_median": m["start_err_median"],
        "end_err_mean": m["end_err_mean"], "end_err_median": m["end_err_median"],
        "frac_within_1s": m["frac_within_1s"], "frac_within_2s": m["frac_within_2s"],
    }
    return summary, pd.DataFrame(params_log), pooled

"""
Оконная оценка F1 по схеме из статьи (по просьбе пользователя).

Поездка режется на окна 3.5 с со сдвигом 1 с. Метка окна — мода меток
размеченных кадров внутри окна; если ни один кадр не размечен — "other".
Прогноз окна строится тем же правилом из покадровых прогнозов метода (кадр,
который метод не отнёс к повороту/развороту, считается неразмеченным).
Для каждого класса — точность, полнота, F1 по окнам.

Кадр = отсчёт ряда ω (1 Гц), т.е. в окне 3.5 с — 4 кадра.
Классы: left, right, total left, total right, other. Перестроения
(line_change) в разметке — "other" (как и в основной методике — "не целевой
манёвр"); braking/acceleration/no maneuver в прогнозе — "other".
Ничья в моде — в пользу класса, встретившегося в окне раньше.

Два варианта охвата:
  paper     — все окна всех поездок, неразмеченные окна — "other" (буквально
              по статье; но наша разметка неполная, поэтому корректно
              найденные неразмеченные повороты засчитываются как FP);
  labeled   — только окна, где есть хотя бы один размеченный кадр
              (аналог known-segments в основной методике).

Методы — как в пайплайне, с фиксированными параметрами (без подбора здесь):
  pelt   — src.maneuvers.pelt_maneuvers (мягкий клип, rbf, pen=1.5, без сдвига)
  window — src.maneuvers.window_maneuvers (W=8 с, порог 25°)
Выход: RESULTS_DIR/ch2/window_level_f1/per_class.csv, confusion_*.csv
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from eval_boundaries import load_labels, load_trips, OMEGA_DIR  # noqa: E402
from src.maneuvers.maneuver_types import classify_maneuver, longitudinal_acceleration, refine_by_speed  # noqa: E402
from src.maneuvers.pelt_maneuvers import soft_clip, find_segments, DEFAULT_PELT_PARAMS  # noqa: E402
from src.maneuvers.window_maneuvers import find_maneuver_intervals, split_into_segments, DEFAULT_WINDOW_PARAMS  # noqa: E402

from config import RESULTS_DIR  # noqa: E402

OUT = RESULTS_DIR / "ch2" / "window_level_f1"
CLASSES = ["left", "right", "total left", "total right", "other"]
TURNS = set(CLASSES[:4])
WIN_MS, STEP_MS = 3500, 1000


def frame_labels(trip, labels):
    """Метка каждого кадра по разметке (None — кадр не размечен)."""
    out = [None] * len(trip.datetime_ms)
    for _, r in labels[labels["record_id"] == trip.record_id].iterrows():
        cls = r["type_norm"] if r["type_norm"] in TURNS else "other"
        mask = (trip.datetime_ms >= r["maneuver_start"]) & (trip.datetime_ms <= r["maneuver_end"])
        for i in np.where(mask)[0]:
            out[i] = cls
    return out


def frame_predictions(segments, n):
    out = [None] * n
    for p1, p2, kind in segments:
        if kind in TURNS:
            for i in range(p1, p2 + 1):
                out[i] = kind
    return out


def pelt_segments(trip, speed, t):
    p = DEFAULT_PELT_PARAMS
    s = soft_clip(trip.gr_z, p["soft_clip"])
    segs = [(a, b, classify_maneuver(float(s[a:b + 1].sum()), t[b] - t[a])) for a, b in find_segments(s, p["pen"], p["min_size"])]
    return refine_by_speed(segs, speed, longitudinal_acceleration(speed, t))


def window_segments(trip, speed, t):
    p = DEFAULT_WINDOW_PARAMS
    g = trip.gr_z
    iv = find_maneuver_intervals(g, p["width"], p["step"], p["angle_threshold"])
    segs = [(a, b, classify_maneuver(float(g[a:b + 1].sum()), t[b] - t[a]) if m else "no maneuver")
            for a, b, m in split_into_segments(len(g), iv)]
    return refine_by_speed(segs, speed, longitudinal_acceleration(speed, t))


def window_mode(frames):
    labeled = [f for f in frames if f is not None]
    if not labeled:
        return "other", False
    counts = Counter(labeled)
    best = max(counts.values())
    return next(f for f in labeled if counts[f] == best), True


def windows(trip, gt_frames, pred_frames):
    dt = trip.datetime_ms
    rows = []
    for t0 in range(int(dt[0]), int(dt[-1]) - WIN_MS + 1, STEP_MS):
        idx = np.where((dt >= t0) & (dt < t0 + WIN_MS))[0]
        if len(idx) == 0:
            continue
        gt, has_label = window_mode([gt_frames[i] for i in idx])
        pred, _ = window_mode([pred_frames[i] for i in idx])
        rows.append((gt, pred, has_label))
    return rows


def per_class(rows, classes=CLASSES):
    gt = np.array([r[0] for r in rows])
    pr = np.array([r[1] for r in rows])
    out = []
    for c in classes:
        tp = int(((pr == c) & (gt == c)).sum())
        fp = int(((pr == c) & (gt != c)).sum())
        fn = int(((pr != c) & (gt == c)).sum())
        p = tp / (tp + fp) if tp + fp else float("nan")
        r = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * p * r / (p + r) if (tp + fp) and (tp + fn) and (p + r) > 0 else float("nan")
        out.append({"class": c, "support": int((gt == c).sum()), "tp": tp, "fp": fp, "fn": fn,
                    "precision": p, "recall": r, "f1": f1})
    df = pd.DataFrame(out)
    macro4 = df[df["class"] != "other"]["f1"].mean()   # macro-F1 по классам манёвров
    macro5 = df["f1"].mean()
    acc = float((gt == pr).mean())
    return df, macro4, macro5, acc, pd.crosstab(pd.Series(gt, name="label"), pd.Series(pr, name="predicted"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    trips = load_trips(labels)
    all_rows = {m: [] for m in ("pelt", "window")}
    for rid, trip in trips.items():
        speed = pd.read_csv(OMEGA_DIR / str(trip.driver_id) / f"{trip.trip_start}.csv", usecols=["speed"])["speed"].to_numpy()
        ts = trip.datetime_ms // 1000
        t = ts - ts[0]
        gt = frame_labels(trip, labels)
        for m, fn in (("pelt", pelt_segments), ("window", window_segments)):
            all_rows[m] += windows(trip, gt, frame_predictions(fn(trip, speed, t), len(t)))

    tables = []
    for m, rows in all_rows.items():
        for scope in ("paper", "labeled"):
            sel = rows if scope == "paper" else [r for r in rows if r[2]]
            df, macro4, macro5, acc, conf = per_class(sel)
            df.insert(0, "scope", scope)
            df.insert(0, "method", m)
            df["macro_f1_4_turns"] = macro4
            df["macro_f1_5_classes"] = macro5
            df["accuracy"] = acc
            df["n_windows"] = len(sel)
            tables.append(df)
            conf.to_csv(OUT / f"confusion_{m}_{scope}.csv")
            print(f"\n=== {m}, охват: {scope} ({len(sel)} окон) — accuracy {acc:.3f}, "
                  f"macro-F1 по 4 классам поворотов {macro4:.3f}, по 5 классам {macro5:.3f}")
            print(df[["class", "support", "precision", "recall", "f1"]].round(3).to_string(index=False))
    pd.concat(tables, ignore_index=True).to_csv(OUT / "per_class.csv", index=False)
    print(f"\nсохранено в {OUT}/")


if __name__ == "__main__":
    main()

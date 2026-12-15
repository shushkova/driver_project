"""
Финальное сравнение для текста диссертации: метод на основе PELT (ruptures)
против метода фиксированных скользящих окон — все варианты на одних и тех
же данных (82 целевых манёвра, 27 поездок, 3 водителя) и по одной методике:
known-segments фильтр, target-only метрики, 5-fold CV по поездкам с подбором
параметров по F1 на train, бутстреп 95% CI (seed=42).

Варианты:
  pelt_tz          — PELT как в ТЗ ("основной метод"): rbf, жёсткий клип ±100,
                     pen∈{2,3,4,6,8}, тип/фильтр calculate_maneuver_type;
  pelt_best        — PELT в лучшей конфигурации, как в пайплайне: мягкий
                     tanh-клип, rbf, pen∈{1,1.5,2}, геометрические пороги типа,
                     без сдвига границ;
  pelt_best_shift  — то же + сдвиг границ по скорости (начало торможения —
                     конец разгона, как в разметке), тип по расширенному участку;
  window_tz        — фиксированные окна как в ТЗ: W∈{4,6,8,10} с, шаг 1 с,
                     порог 25°, без фильтра по типу;
  window_best      — те же окна + геометрические пороги типа.

Тип и оконная оценка считаются в двух вариантах классов: 4 класса
(поворот налево/направо, разворот налево/направо) и 3 класса (развороты
объединены: поворот налево, поворот направо, разворот). Событийный F1 по IoU
от типа не зависит.

Выход (RESULTS_DIR/ch2/final_comparison/): final_table.csv, iou_curve.csv, window_level.csv (4 класса),
window_level_3cls.csv (3 класса), f1_vs_iou.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from config import RESULTS_DIR  # noqa: E402
from detectors import (cross_validate_generic, evaluate_detector, make_pelt, make_window,  # noqa: E402
                       OLD, GEOM, _TYPES)
from eval_boundaries import load_labels, load_trips, target_only, bootstrap_metrics, sliding_window_detect, SEED  # noqa: E402
from window_level_f1 import windows as level_windows, per_class, TURNS  # noqa: E402

OUT = RESULTS_DIR / "ch2" / "final_comparison"

VARIANTS = {
    "pelt_tz": ("PELT как в ТЗ", make_pelt("hard", OLD),
                [{"pen": p} for p in (2, 3, 4, 6, 8)], {"pen": 2}),
    "pelt_best": ("PELT, лучшая конфигурация (без сдвига)", make_pelt("soft", GEOM, False, "core"),
                  [{"pen": p} for p in (1, 1.5, 2)], {"pen": 1.5}),
    "pelt_best_shift": ("PELT, лучшая конфигурация + сдвиг по скорости", make_pelt("soft", GEOM, True, "ext"),
                        [{"pen": p, "mb": mb, "mf": mf} for p in (1, 1.5, 2) for mb in (5, 10, 20) for mf in (5, 10)],
                        {"pen": 1.5, "mb": 10, "mf": 5}),
    "window_tz": ("Окна как в ТЗ", lambda t, p: sliding_window_detect(t, {"W": p["W"], "s": 1, "angle_threshold": 25.0}),
                  [{"W": w} for w in (4, 6, 8, 10)], {"W": 8}),
    "window_best": ("Окна + геометрические пороги типа", make_window(GEOM),
                    [{"W": w} for w in (4, 6, 8, 10)], {"W": 8}),
}
HAS_TYPES = {"pelt_tz", "pelt_best", "pelt_best_shift", "window_best"}
MERGE_U_TURNS = {"total left": "u-turn", "total right": "u-turn"}
CLASSES_3 = ["left", "right", "u-turn", "other"]


def merge3(cls):
    return MERGE_U_TURNS.get(cls, cls)


def frame_preds(trip, dets):
    out = [None] * len(trip.datetime_ms)
    for d in dets:
        typ = _TYPES.get((d.record_id, d.t_start, d.t_end))
        if typ in TURNS:
            for i in np.where((trip.datetime_ms >= d.t_start) & (trip.datetime_ms <= d.t_end))[0]:
                out[i] = typ
    return out


def frame_gt(trip, labels):
    out = [None] * len(trip.datetime_ms)
    for _, r in labels[labels["record_id"] == trip.record_id].iterrows():
        cls = r["type_norm"] if r["type_norm"] in TURNS else "other"
        for i in np.where((trip.datetime_ms >= r["maneuver_start"]) & (trip.datetime_ms <= r["maneuver_end"]))[0]:
            out[i] = cls
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    trips = load_trips(labels)
    tgt = target_only(labels)

    table, curve, level, level3 = [], [], [], []
    for key, (name, fn, grid, fixed) in VARIANTS.items():
        summary, plog, pooled = cross_validate_generic(fn, grid, labels, trips, seed=SEED)
        boot = bootstrap_metrics(tgt, pooled, n_boot=1000, seed=SEED)
        row = {"variant": key, "name": name, **{k: summary[k] for k in
               ("tp", "fp", "fn", "precision", "recall", "f1", "start_err_median", "end_err_median",
                "frac_within_1s", "frac_within_2s")},
               "f1_ci_low": boot["f1_ci"][0], "f1_ci_high": boot["f1_ci"][1],
               "precision_ci_low": boot["precision_ci"][0], "precision_ci_high": boot["precision_ci"][1],
               "recall_ci_low": boot["recall_ci"][0], "recall_ci_high": boot["recall_ci"][1],
               "cv_chosen_params": "; ".join(sorted({str({k: v for k, v in r.items() if k not in ('fold', 'train_f1')})
                                                    for r in plog.to_dict("records")}))}
        if key in HAS_TYPES:
            pairs = [(tgt.loc[m["gt_idx"], "type_norm"], _TYPES[(m["det"].record_id, m["det"].t_start, m["det"].t_end)])
                     for m in pooled.matched]
            row["type_acc_of_found"] = sum(a == b for a, b in pairs) / len(pairs) if pairs else float("nan")
            row["found_and_type_correct"] = sum(a == b for a, b in pairs)
            ok3 = sum(merge3(a) == merge3(b) for a, b in pairs)
            row["type_acc_of_found_3cls"] = ok3 / len(pairs) if pairs else float("nan")
            row["found_and_type_correct_3cls"] = ok3
        table.append(row)

        for thr in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            m, _ = evaluate_detector(fn, labels, trips, fixed, iou_threshold=thr)
            curve.append({"variant": key, "name": name, "iou_threshold": thr,
                          "f1": m["f1"], "precision": m["precision"], "recall": m["recall"]})

        if key in HAS_TYPES:
            rows = []
            for trip in trips.values():
                rows += level_windows(trip, frame_gt(trip, labels), frame_preds(trip, fn(trip, fixed)))
            sel = [r for r in rows if r[2]]
            df, macro4, macro5, acc, _ = per_class(sel)
            level.append({"variant": key, "name": name, "n_windows": len(sel), "macro_f1_turns": macro4,
                          "macro_f1_all": macro5, "accuracy": acc,
                          **{f"f1_{c}": v for c, v in zip(df["class"], df["f1"])}})
            sel3 = [(merge3(g), merge3(pr), h) for g, pr, h in sel]
            df3, m3, m3all, acc3, conf3 = per_class(sel3, CLASSES_3)
            level3.append({"variant": key, "name": name, "n_windows": len(sel3), "macro_f1_maneuvers": m3,
                           "macro_f1_all": m3all, "accuracy": acc3,
                           **{f"{k}_{c}": v for c, pp, rr, ff in zip(df3["class"], df3["precision"], df3["recall"], df3["f1"])
                              for k, v in (("precision", pp), ("recall", rr), ("f1", ff))}})
            conf3.to_csv(OUT / f"confusion_3cls_{key}.csv")
        print(f"{name:<48} F1={summary['f1']:.3f} [{boot['f1_ci'][0]:.3f}, {boot['f1_ci'][1]:.3f}]", flush=True)

    pd.DataFrame(table).to_csv(OUT / "final_table.csv", index=False)
    curve_df = pd.DataFrame(curve)
    curve_df.to_csv(OUT / "iou_curve.csv", index=False)
    pd.DataFrame(level).to_csv(OUT / "window_level.csv", index=False)
    pd.DataFrame(level3).to_csv(OUT / "window_level_3cls.csv", index=False)
    plot_curve(curve_df)
    print(f"\nсохранено в {OUT}/")


def plot_curve(curve_df):
    # Категориальные цвета в фиксированном порядке (палитра проверена validate_palette.js);
    # два цвета ниже 3:1 к фону — поэтому прямые подписи и разные маркеры.
    series = [("pelt_tz", "PELT как в ТЗ", "#2a78d6", "o"),
              ("pelt_best", "PELT, лучшая (без сдвига)", "#eb6834", "s"),
              ("pelt_best_shift", "PELT, лучшая + сдвиг", "#1baf7a", "^"),
              ("window_best", "Окна + геом. пороги", "#eda100", "D")]
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for key, label, color, marker in series:
        d = curve_df[curve_df["variant"] == key]
        ax.plot(d["iou_threshold"], d["f1"], color=color, lw=2, marker=marker, ms=6,
                markeredgecolor="#fcfcfb", markeredgewidth=1.5, label=label)
        last = d.iloc[-1]
        ax.annotate(label, (last["iou_threshold"], last["f1"]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=8, color="#3a3a38")
    ax.axvline(0.5, color="#b8b7ae", lw=1, ls="--")
    ax.text(0.505, 0.97, "IoU = 0.5", transform=ax.get_xaxis_transform(), fontsize=8, color="#6b6a63", va="top")
    ax.set_xlabel("Порог IoU для засчитывания совпадения", color="#3a3a38")
    ax.set_ylabel("F1", color="#3a3a38")
    ax.set_xlim(0.08, 0.92)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color="#e6e5df", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b8b7ae")
    ax.tick_params(colors="#6b6a63", labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("F1 обнаружения манёвров в зависимости от порога IoU", fontsize=10, color="#1f1f1d", loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "f1_vs_iou.png", facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()

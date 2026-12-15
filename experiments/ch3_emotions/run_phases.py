"""
Глава 3: эмоции по фазам манёвров по всем водителям.

Запуск из корня репозитория:
    python experiments/ch3_emotions/run_phases.py

Результаты — RESULTS_DIR/ch3/.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.emotions import maneuver_phases as mp  # noqa: E402

from config import COMBINED_DIR as DATA_DIR, RESULTS_DIR  # noqa: E402

OUT_DIR = RESULTS_DIR / "ch3"
SEED = 42

TYPE_LABELS = {'left': 'Поворот налево', 'right': 'Поворот направо', 'u_turn': 'Разворот',
               'braking': 'Торможение', 'acceleration': 'Разгон'}
PHASE_LABELS = {'before': 'до', 'during': 'во время', 'after': 'после'}
EMOTION_LABELS = {'neutral': 'Нейтральное состояние', 'happiness': 'Радость', 'sadness': 'Грусть',
                  'surprise': 'Удивление', 'fear': 'Страх', 'disgust': 'Отвращение', 'anger': 'Гнев'}

# категориальные цвета проверены dataviz/validate_palette.js (light); у #1baf7a, #eda100, #e87ba4 контраст < 3:1,
# поэтому тип дублируется маркером и типом линии
TYPE_STYLE = {'left': dict(color="#2a78d6", marker="o", ls="-"),
              'right': dict(color="#eb6834", marker="s", ls="--"),
              'u_turn': dict(color="#1baf7a", marker="^", ls=":"),
              'braking': dict(color="#eda100", marker="D", ls="-."),
              'acceleration': dict(color="#e87ba4", marker="v", ls=(0, (1, 1)))}
# фазы упорядочены во времени — порядковая шкала одного тона (светлый → тёмный)
PHASE_COLORS = {'before': "#6da7ec", 'during': "#2a78d6", 'after': "#104281"}
INK, MUTED, GRID ="#222222", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.family": "Times New Roman", "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold", "pdf.fonttype": 42,
    "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
    "xtick.labelsize": 12, "ytick.labelsize": 11, "legend.fontsize": 13,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
})


def collect():
    tables, baselines, turns_all = [], [], []
    for path in tqdm(sorted(DATA_DIR.glob("*.csv"))):
        driver_id = path.stem
        frames, segments = mp.load_driver(path)
        table, baseline = mp.driver_phase_table(driver_id, frames, segments)
        if len(table):
            tables.append(table)
        baselines.append(baseline)
        turns = mp.select_maneuvers(segments).assign(driver_id=driver_id,
                                                   has_baseline=baseline['n_frames'] >= mp.MIN_BASELINE_FRAMES)
        # есть ли хоть один кадр внутри манёвра — для таблицы числа манёвров
        ts = frames.index.to_numpy()
        turns['any_frame'] = (np.searchsorted(ts, turns['end_ts'], side='right')
                              > np.searchsorted(ts, turns['start_ts'], side='left'))
        turns_all.append(turns)
    return (pd.concat(tables, ignore_index=True), pd.DataFrame(baselines).rename_axis('driver_id'),
            pd.concat(turns_all, ignore_index=True))


def maneuver_counts(turns: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Число манёвров по трём типам на каждом шаге отбора (3.3)."""
    phases = table.drop_duplicates(['maneuver_id', 'phase']).pivot_table(
        index=['maneuver_type', 'maneuver_id'], columns='phase', aggfunc='size', fill_value=0).reset_index()
    rows = []
    for c in mp.MANEUVER_TYPES:
        t = turns[turns['maneuver_type'] == c]
        p = phases[phases['maneuver_type'] == c]
        ok = t['analyzed'] & t['has_baseline']
        rows.append({
            'maneuver_type': c,
            'detected': len(t),
            'angle_over_max': int((~t['analyzed']).sum()),
            'driver_without_baseline': int((t['analyzed'] & ~t['has_baseline']).sum()),
            'any_video_frame': int((ok & t['any_frame']).sum()),
            'analyzed_any_phase': len(p),
            **{f'with_{ph}': int(p.get(ph, pd.Series(dtype=int)).sum()) for ph in mp.PHASES},
            'with_all_phases': int((p[mp.PHASES].sum(axis=1) == 3).sum()) if set(mp.PHASES) <= set(p) else 0,
        })
    counts = pd.DataFrame(rows)
    total = counts.drop(columns='maneuver_type').sum().to_frame().T.assign(maneuver_type='total')
    return pd.concat([counts, total], ignore_index=True)


def plot_dynamics(agg: pd.DataFrame, value: str, path: Path):
    """Малые кратные: панель на эмоцию, ось X — фазы, линия на тип манёвра, усы — 95 % ДИ."""
    is_delta = value == 'delta'
    col, lo, hi = ('delta_mean', 'delta_ci_low', 'delta_ci_high') if is_delta else ('p_mean', 'p_ci_low', 'p_ci_high')
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    x = np.arange(len(mp.PHASES))
    for ax, emotion in zip(axes.flat, mp.EMOTIONS):
        sub = agg[agg['emotion'] == emotion]
        if is_delta:
            ax.axhline(0, color=MUTED, lw=0.8)
        else:
            base = (sub['baseline'] * sub['n_maneuvers']).sum() / sub['n_maneuvers'].sum()
            ax.axhline(base, color=MUTED, lw=1, ls=(0, (4, 3)))
        for i, c in enumerate(mp.MANEUVER_TYPES):
            s = sub[sub['maneuver_type'] == c].set_index('phase').reindex(mp.PHASES)
            st = TYPE_STYLE[c]
            xs = x + (i - (len(mp.MANEUVER_TYPES) - 1) / 2) * 0.06
            ax.errorbar(xs, s[col], yerr=[s[col] - s[lo], s[hi] - s[col]], color=st['color'], ls=st['ls'],
                        lw=2, marker=st['marker'], ms=7, mec="white", mew=0.8, elinewidth=1, capsize=0)
        ax.set_title(EMOTION_LABELS[emotion], color=INK, loc="left")
        ax.set_xticks(x, [PHASE_LABELS[p] for p in mp.PHASES])
        ax.set_xlim(-0.35, len(mp.PHASES) - 0.65)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace('.', ',').replace('-', '−')))
    for ax in axes[:, 0]:
        ax.set_ylabel("Отклонение от фона, Δ" if is_delta else "Интенсивность, p̄")

    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    handles = [plt.Line2D([], [], lw=2, ms=7, mec="white", **TYPE_STYLE[c]) for c in mp.MANEUVER_TYPES]
    labels = [TYPE_LABELS[c] for c in mp.MANEUVER_TYPES]
    if not is_delta:
        handles.append(plt.Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3))))
        labels.append("Средний фон в поездках")
    legend_ax.legend(handles, labels, loc="center left", frameon=False)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


EMOTION_STYLE = {'neutral': dict(color="#6b6b6b", marker="o", ls="-"),
                 'happiness': dict(color="#eda100", marker="s", ls="-"),
                 'sadness': dict(color="#2a78d6", marker="v", ls="--"),
                 'surprise': dict(color="#1baf7a", marker="^", ls="-."),
                 'fear': dict(color="#8a5cd1", marker="D", ls=":"),
                 'disgust': dict(color="#8c6d31", marker="P", ls=(0, (1, 1))),
                 'anger': dict(color="#d6402a", marker="X", ls="--")}


def plot_by_maneuver(agg: pd.DataFrame, value: str, path: Path):
    """Малые кратные «наоборот»: панель на тип манёвра, ось X — фазы, линия на эмоцию, усы — 95 % ДИ.
    p̄ — логарифмическая шкала (вероятности эмоций различаются в 25 раз), Δ — общая линейная."""
    is_delta = value == 'delta'
    col, lo, hi = ('delta_mean', 'delta_ci_low', 'delta_ci_high') if is_delta else ('p_mean', 'p_ci_low', 'p_ci_high')
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.6), sharey=True)
    x = np.arange(len(mp.PHASES))
    for ax, c in zip(axes.flat, mp.MANEUVER_TYPES):
        sub = agg[agg['maneuver_type'] == c]
        if is_delta:
            ax.axhline(0, color=MUTED, lw=0.8)
        for i, e in enumerate(mp.EMOTIONS):
            s = sub[sub['emotion'] == e].set_index('phase').reindex(mp.PHASES)
            st = EMOTION_STYLE[e]
            xs = x + (i - (len(mp.EMOTIONS) - 1) / 2) * 0.05
            ax.errorbar(xs, s[col], yerr=[s[col] - s[lo], s[hi] - s[col]], color=st['color'], ls=st['ls'],
                        lw=1.8, marker=st['marker'], ms=6.5, mec="white", mew=0.7, elinewidth=0.9, capsize=0)
        ax.set_title(TYPE_LABELS[c], color=INK, loc="left")
        ax.set_xticks(x, [PHASE_LABELS[p] for p in mp.PHASES])
        ax.set_xlim(-0.35, len(mp.PHASES) - 0.65)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(labelleft=True)
    if not is_delta:
        axes.flat[0].set_yscale("log")
        ticks = [0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5]
        for ax in axes.flat[:len(mp.MANEUVER_TYPES)]:
            ax.set_yticks(ticks)
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for ax in axes.flat[:len(mp.MANEUVER_TYPES)]:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace('.', ',').replace('-', '−')))
    for ax in axes[:, 0]:
        ax.set_ylabel("Отклонение от фона, Δ" if is_delta else "Интенсивность, p̄ (лог. шкала)")

    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    handles = [plt.Line2D([], [], lw=1.8, ms=6.5, mec="white", **EMOTION_STYLE[e]) for e in mp.EMOTIONS]
    legend_ax.legend(handles, [EMOTION_LABELS[e] for e in mp.EMOTIONS], loc="center left", frameon=False)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_phase_axis(agg: pd.DataFrame, path: Path):
    """Δ на одной оси: по X — типы манёвров, внутри каждого фазы до / во время / после; линия на эмоцию."""
    fig, ax = plt.subplots(figsize=(15, 5.6))
    n_ph, gap = len(mp.PHASES), 1.0
    pos = {(c, p): i * (n_ph + gap) + j for i, c in enumerate(mp.MANEUVER_TYPES) for j, p in enumerate(mp.PHASES)}
    ax.axhline(0, color=MUTED, lw=0.8)
    for k, e in enumerate(mp.EMOTIONS):
        st = EMOTION_STYLE[e]
        for c in mp.MANEUVER_TYPES:
            s = agg[(agg['maneuver_type'] == c) & (agg['emotion'] == e)].set_index('phase').reindex(mp.PHASES)
            xs = np.array([pos[(c, p)] for p in mp.PHASES]) + (k - (len(mp.EMOTIONS) - 1) / 2) * 0.07
            ax.errorbar(xs, s['delta_mean'], yerr=[s['delta_mean'] - s['delta_ci_low'], s['delta_ci_high'] - s['delta_mean']],
                        color=st['color'], ls=st['ls'], lw=1.6, marker=st['marker'], ms=6, mec="white", mew=0.7,
                        elinewidth=0.8, capsize=0, label=EMOTION_LABELS[e] if c == mp.MANEUVER_TYPES[0] else None)
    for i, c in enumerate(mp.MANEUVER_TYPES):
        x0 = i * (n_ph + gap)
        if i:
            ax.axvline(x0 - (gap + 1) / 2, color=GRID, lw=1)
        ax.text(x0 + (n_ph - 1) / 2, 1.0, TYPE_LABELS[c], transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", color=INK, fontsize=13)
    ax.set_xticks(list(pos.values()), [PHASE_LABELS[p] for _, p in pos])
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlim(-0.5, max(pos.values()) + 0.5)
    ax.set_ylabel("Отклонение от фона, Δ")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace('.', ',').replace('-', '−')))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(mp.EMOTIONS), frameon=False, fontsize=12,
              handlelength=2.6)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_emotion_axis(agg: pd.DataFrame, value: str, path: Path):
    """Панель на тип манёвра; по X — эмоции, внутри эмоции — точки фаз до / во время / после с 95 % ДИ.
    p̄ — логарифмическая шкала с фоном в поездках (черта), Δ — общая линейная шкала."""
    is_delta = value == 'delta'
    col, lo, hi = ('delta_mean', 'delta_ci_low', 'delta_ci_high') if is_delta else ('p_mean', 'p_ci_low', 'p_ci_high')
    fig, axes = plt.subplots(len(mp.MANEUVER_TYPES), 1, figsize=(12, 2.6 * len(mp.MANEUVER_TYPES)), sharex=True,
                             sharey=True, gridspec_kw=dict(hspace=0.3))
    x = np.arange(len(mp.EMOTIONS))
    width = 0.22
    for ax, c in zip(axes, mp.MANEUVER_TYPES):
        sub = agg[agg['maneuver_type'] == c]
        if is_delta:
            ax.axhline(0, color=MUTED, lw=0.8)
        else:
            ax.hlines(weighted_baseline(sub), x - 1.6 * width, x + 1.6 * width, color=INK, lw=1.2, ls=(0, (3, 2)))
        for k, ph in enumerate(mp.PHASES):
            s = sub[sub['phase'] == ph].set_index('emotion').reindex(mp.EMOTIONS)
            ax.errorbar(x + (k - 1) * width, s[col], yerr=[s[col] - s[lo], s[hi] - s[col]], fmt="o", ms=7,
                        color=PHASE_COLORS[ph], mec="white", mew=0.8, elinewidth=1.4, capsize=0,
                        label=PHASE_LABELS[ph])
        for b in x[:-1] + 0.5:
            ax.axvline(b, color=GRID, lw=0.8)
        ax.set_title(TYPE_LABELS[c], color=INK, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_xlim(-0.5, len(mp.EMOTIONS) - 0.5)
    if not is_delta:
        axes[0].set_yscale("log")
        for ax in axes:
            ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5])
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    for ax in axes:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace('.', ',').replace('-', '−')))
    axes[-1].set_xticks(x, [EMOTION_LABELS[e].replace(' ', '\n') for e in mp.EMOTIONS])
    fig.supylabel("Отклонение от фона, Δ" if is_delta else "Интенсивность, p̄ (лог. шкала)", color=INK, x=0.06)
    handles, labels = axes[0].get_legend_handles_labels()
    if not is_delta:
        handles.append(plt.Line2D([], [], color=INK, lw=1.2, ls=(0, (3, 2))))
        labels.append("средний фон в поездках")
    fig.legend(handles, labels, title="Фаза", loc="upper center", bbox_to_anchor=(0.5, 0.075), ncol=len(labels),
               frameon=False)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def weighted_baseline(sub: pd.DataFrame) -> pd.Series:
    """Фон по эмоциям для набора строк агрегата: среднее b, взвешенное числом манёвров."""
    w = sub['baseline'] * sub['n_maneuvers']
    return (w.groupby(sub['emotion'], observed=True).sum()
            / sub['n_maneuvers'].groupby(sub['emotion'], observed=True).sum()).reindex(mp.EMOTIONS)


def plot_maneuver_profile(agg: pd.DataFrame, maneuver_type: str, value: str, path: Path):
    """Рисунок одного типа манёвра: p̄ по фазам с фоном водителей (value='p') или Δ (value='delta');
    усы — 95 % ДИ."""
    is_delta = value == 'delta'
    col, lo, hi = ('delta_mean', 'delta_ci_low', 'delta_ci_high') if is_delta else ('p_mean', 'p_ci_low', 'p_ci_high')
    sub = agg[agg['maneuver_type'] == maneuver_type]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    x = np.arange(len(mp.EMOTIONS))
    width = 0.26
    for k, phase in enumerate(mp.PHASES):
        s = sub[sub['phase'] == phase].set_index('emotion').reindex(mp.EMOTIONS)
        ax.bar(x + (k - 1) * width, s[col], yerr=[s[col] - s[lo], s[hi] - s[col]],
               width=width, color=PHASE_COLORS[phase], edgecolor="white", linewidth=1.5,
               error_kw=dict(ecolor=INK, elinewidth=0.9, capsize=0),
               label=PHASE_LABELS[phase])
    phase_legend = ax.legend(title="Фаза", loc="lower right" if is_delta else "upper right",
                             frameon=False, ncol=3)
    if is_delta:
        ax.axhline(0, color=MUTED, lw=0.8)
    else:
        # фон водителей — короткая черта над группой эмоции (взвешен числом манёвров); своя легенда
        base = ax.hlines(weighted_baseline(sub), x - 1.5 * width, x + 1.5 * width, color=INK, lw=1.5,
                         ls=(0, (3, 2)))
        ax.add_artist(phase_legend)
        ax.legend([base], ["Средний фон в поездках"], loc="upper right", bbox_to_anchor=(1, 0.72), frameon=False)

    ax.set_ylabel("Отклонение от фона, Δ" if is_delta else "Интенсивность, p̄")
    ax.set_title(TYPE_LABELS[maneuver_type], color=INK, loc="left")
    ax.set_xticks(x, [EMOTION_LABELS[e].replace(' ', '\n') for e in mp.EMOTIONS])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace('.', ',').replace('-', '−')))
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def thesis_table(agg: pd.DataFrame, maneuver_type: str) -> pd.DataFrame:
    """Таблица для текста по одному типу манёвра, с десятичной запятой: строки — эмоции,
    на каждую фазу p̄, Δ̄ [95 % ДИ] и относительное отклонение (p̄ − b)/b, %."""
    sub = agg[agg['maneuver_type'] == maneuver_type]
    out = pd.DataFrame(index=mp.EMOTIONS)
    for phase in mp.PHASES:
        s = sub[sub['phase'] == phase].set_index('emotion').reindex(mp.EMOTIONS)
        name = PHASE_LABELS[phase]
        out[f'{name}: p̄'] = s['p_mean'].map('{:.3f}'.format)
        out[f'{name}: Δ [95 % ДИ]'] = [f"{d:+.3f} [{lo:+.3f}; {hi:+.3f}]" for d, lo, hi
                                       in zip(s['delta_mean'], s['delta_ci_low'], s['delta_ci_high'])]
        out[f'{name}: отн., %'] = (100 * s['delta_rel_mean']).map('{:+.1f}'.format)
    out.insert(0, 'фон b', weighted_baseline(sub).map('{:.3f}'.format))
    out = out.apply(lambda col: col.str.replace('.', ',', regex=False))
    return out.rename(index=EMOTION_LABELS).rename_axis('Эмоция')


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table, baselines, turns = collect()
    table.to_csv(OUT_DIR / "phase_deltas.csv", index=False)
    baselines.to_csv(OUT_DIR / "driver_baselines.csv")
    turns.to_csv(OUT_DIR / "maneuvers.csv", index=False)

    agg = mp.aggregate(table, seed=SEED)
    agg.to_csv(OUT_DIR / "aggregated.csv", index=False)
    (OUT_DIR / "aggregated_thesis.csv").unlink(missing_ok=True)  # заменена таблицами по типам
    for c in mp.MANEUVER_TYPES:
        thesis_table(agg, c).to_csv(OUT_DIR / f"thesis_table_{c}.csv", sep=';')
        for old in OUT_DIR.glob(f"emotion_profile_{c}.*"):  # прежний вариант: обе панели на одном рисунке
            old.unlink()
        plot_maneuver_profile(agg, c, 'p', OUT_DIR / f"emotion_profile_{c}_abs")
        plot_maneuver_profile(agg, c, 'delta', OUT_DIR / f"emotion_profile_{c}_delta")

    counts = maneuver_counts(turns, table)
    counts.to_csv(OUT_DIR / "maneuver_counts.csv", index=False)

    share = (table.drop_duplicates('maneuver_id').groupby('driver_id').size()
             .sort_values(ascending=False).rename('n_maneuvers').to_frame())
    share['share'] = share['n_maneuvers'] / share['n_maneuvers'].sum()
    share.to_csv(OUT_DIR / "maneuvers_per_driver.csv")

    plot_dynamics(agg, 'p', OUT_DIR / "emotion_dynamics_abs")
    plot_dynamics(agg, 'delta', OUT_DIR / "emotion_dynamics_delta")
    plot_by_maneuver(agg, 'p', OUT_DIR / "emotion_by_maneuver_abs")
    plot_by_maneuver(agg, 'delta', OUT_DIR / "emotion_by_maneuver_delta")
    plot_phase_axis(agg, OUT_DIR / "emotion_phase_axis_delta")
    plot_emotion_axis(agg, 'p', OUT_DIR / "emotion_axis_abs")
    plot_emotion_axis(agg, 'delta', OUT_DIR / "emotion_axis_delta")

    pd.set_option('display.width', 200)
    print(counts.to_string(index=False))
    print(baselines['n_frames'].describe())
    src = table.drop_duplicates('maneuver_id')['baseline_source'].value_counts(normalize=True)
    print(f"фон поездки у {src.get('trip', 0):.1%} манёвров, фон водителя (мало кадров в поездке) — у {src.get('driver', 0):.1%}")
    print(share.head(5))
    print(agg[['maneuver_type', 'phase', 'emotion', 'n_maneuvers', 'n_drivers', 'p_mean', 'delta_mean',
               'delta_ci_low', 'delta_ci_high']].round(4).to_string(index=False))


if __name__ == "__main__":
    main()

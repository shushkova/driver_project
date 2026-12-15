"""
Эмоции водителя по фазам манёвров (глава 3).

Заменяет plot_emotion_dynamics из merge_and_visualize (2).ipynb. Отличия от неё:
- окна «до»/«после» τ = 3 с (было 5 с);
- фаза приписывается типу своего манёвра (раньше строки фильтровались по
  собственной метке, и в «до»/«после» поворота почти не было кадров этих фаз);
- фон — по кадрам той же поездки вне [t_н − τ, t_к + τ] всех манёвров водителя; если таких кадров
  меньше MIN_TRIP_BASELINE_FRAMES — по тем же кадрам всех поездок водителя (раньше — все строки
  'no maneuver' одной поездки, включая окна соседних манёвров). Фон поездки выбран по абляции
  (вариант D′): уровень эмоций заметно меняется между
  поездками одного водителя, и сравнение внутри поездки находит втрое больше реакций, чем с фоном водителя;
- среднее по кадрам внутри манёвра, затем по манёврам (раньше — по строкам),
  без отсечения по квантилям 10–90 %;
- развороты налево и направо — один класс;
- кроме трёх типов поворотов из 1.4 анализируются торможение и разгон (сегменты
  'braking'/'acceleration' из src.maneuvers.maneuver_types.refine_by_speed): по согласованию
  с автором — расширение метода; их окна тоже исключаются из фона.

Вход — COMBINED_DIR/<driver>.csv (config.py, src/pipeline/merge_emotions.py) (поездки водителя с разметкой
манёвров из src.maneuvers.pelt_maneuvers и эмоциями, склеенными по секундам).
Видео есть только 20-секундными клипами вокруг критических событий, поэтому:
- фаза берётся, только если покрыта кадрами достаточно (MIN_SIDE_FRAMES,
  MIN_DURING_COVERAGE), фазы одного манёвра проверяются независимо;
- водитель исключается, если кадров фона меньше MIN_BASELINE_FRAMES.
"""
import numpy as np
import pandas as pd

from src.maneuvers.pelt_maneuvers import DEFAULT_PELT_PARAMS, soft_clip

EMOTIONS = ['neutral', 'happiness', 'sadness', 'surprise', 'fear', 'disgust', 'anger']
PHASES = ['before', 'during', 'after']
# три типа поворотов по 1.4 (развороты налево и направо объединены) + торможение и разгон
TYPE_MAP = {'left': 'left', 'right': 'right', 'total left': 'u_turn', 'total right': 'u_turn',
            'braking': 'braking', 'acceleration': 'acceleration'}
MANEUVER_TYPES = ['left', 'right', 'u_turn', 'braking', 'acceleration']

TAU = 3                     # с, длина окон «до» и «после»
MAX_ABS_ANGLE = 225.0       # °, манёвры с большим |Ψ| (кольца, склейки поворотов) не анализируются, но исключаются из фона
MIN_SIDE_FRAMES = 2         # из TAU кадров в фазах «до»/«после»
MIN_DURING_COVERAGE = 0.5   # доля секунд манёвра, покрытых кадрами
MIN_BASELINE_FRAMES = 60    # кадров фона на водителя
MIN_TRIP_BASELINE_FRAMES = 20  # кадров фона в поездке, иначе берётся фон водителя

OUTPUT_COLUMNS = ['driver_id', 'trip_id', 'maneuver_id', 'maneuver_type', 't_start', 't_end', 'phase',
                  'emotion', 'p_mean', 'baseline', 'delta', 'n_frames', 'coverage', 'angle', 'baseline_source']

_READ_COLUMNS = ['timestamp', 't', 'latitude', 'gr_z', 'maneuver', 'start_ts', 'end_ts', *EMOTIONS]


def load_driver(path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Кадры эмоций (по одному на секунду) и сегменты разметки одного водителя.

    frames: index — timestamp (с), колонки EMOTIONS; вероятности нормированы на сумму 1
    (в исходных файлах кадры секунды сведены через max по каждой эмоции, сумма > 1).
    Секунды из перекрывающихся клипов усредняются; кадры вне поездок отбрасываются.

    segments: start_ts, end_ts (оба включительно), maneuver, trip_id (timestamp начала поездки),
    angle — Ψ, сумма gr_z по сегменту после того же tanh-сжатия, что и в PELT, °.
    """
    df = pd.read_csv(path, usecols=_READ_COLUMNS, low_memory=False)

    trip = df[df['latitude'].notna()].drop_duplicates('timestamp').sort_values('timestamp')
    trip = trip.assign(trip_id=trip['timestamp'].where(trip['t'] == 0).ffill().fillna(trip['timestamp'].iloc[0]),
                       gr_z_clipped=soft_clip(trip['gr_z'].to_numpy(), DEFAULT_PELT_PARAMS['soft_clip']))
    segments = (trip.dropna(subset=['start_ts', 'end_ts'])
                .groupby(['start_ts', 'end_ts'], as_index=False)
                .agg(maneuver=('maneuver', 'first'), trip_id=('trip_id', 'first'), angle=('gr_z_clipped', 'sum')))
    segments[['start_ts', 'end_ts', 'trip_id']] = segments[['start_ts', 'end_ts', 'trip_id']].astype(np.int64)

    frames = df.dropna(subset=EMOTIONS).groupby('timestamp')[EMOTIONS].mean()
    frames = frames[frames.index.isin(trip['timestamp'])]
    frames = frames.div(frames.sum(axis=1), axis=0)
    frames.index = frames.index.astype(np.int64)
    return frames, segments


def select_maneuvers(segments: pd.DataFrame) -> pd.DataFrame:
    """Манёвры всех типов TYPE_MAP (включая |Ψ| > MAX_ABS_ANGLE — они нужны для фона) с типом и флагом анализа."""
    turns = segments[segments['maneuver'].isin(TYPE_MAP)].copy()
    turns['maneuver_type'] = turns['maneuver'].map(TYPE_MAP)
    turns['analyzed'] = turns['angle'].abs() <= MAX_ABS_ANGLE
    return turns.reset_index(drop=True)


def _in_intervals(ts: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Маска ts, попавших хотя бы в один отрезок [start, end]."""
    delta = np.zeros(len(ts) + 1, dtype=np.int64)
    np.add.at(delta, np.searchsorted(ts, starts, side='left'), 1)
    np.add.at(delta, np.searchsorted(ts, ends, side='right'), -1)
    return np.cumsum(delta)[:-1] > 0


def baseline_frames_mask(frames: pd.DataFrame, turns: pd.DataFrame) -> np.ndarray:
    """T_0 (2.2): кадры вне фаз «до», «во время» и «после» всех манёвров водителя."""
    return ~_in_intervals(frames.index.to_numpy(), turns['start_ts'].to_numpy() - TAU,
                          turns['end_ts'].to_numpy() + TAU)


def phase_windows(turns: pd.DataFrame) -> pd.DataFrame:
    """Окна фаз (2.1) по одному на (манёвр, фаза), границы включительно, в секундах."""
    s, e = turns['start_ts'], turns['end_ts']
    bounds = {'before': (s - TAU, s - 1), 'during': (s, e), 'after': (e + 1, e + TAU)}
    parts = [turns.assign(phase=phase, phase_start=a, phase_end=b) for phase, (a, b) in bounds.items()]
    return pd.concat(parts, ignore_index=True)


def phase_means(frames: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Средние p_e по кадрам каждого окна, число кадров и покрытие; окна без достаточного покрытия отброшены."""
    ts = frames.index.to_numpy()
    cumsum = np.vstack([np.zeros(len(EMOTIONS)), np.cumsum(frames[EMOTIONS].to_numpy(), axis=0)])
    i0 = np.searchsorted(ts, windows['phase_start'].to_numpy(), side='left')
    i1 = np.searchsorted(ts, windows['phase_end'].to_numpy(), side='right')
    n_frames = i1 - i0
    length = (windows['phase_end'] - windows['phase_start'] + 1).to_numpy()

    out = windows.assign(n_frames=n_frames, coverage=n_frames / length)
    enough = np.where(out['phase'] == 'during', out['coverage'] >= MIN_DURING_COVERAGE,
                      out['n_frames'] >= MIN_SIDE_FRAMES)
    means = (cumsum[i1] - cumsum[i0]) / np.maximum(n_frames, 1)[:, None]
    out[EMOTIONS] = means
    return out[enough].reset_index(drop=True)


def trip_baselines(frames: pd.DataFrame, segments: pd.DataFrame, t0: np.ndarray) -> pd.DataFrame:
    """Фон каждой поездки по кадрам T_0 этой поездки: index — trip_id, колонки EMOTIONS + n_frames."""
    trips = segments.groupby('trip_id')['start_ts'].min().sort_values()
    ts = frames.index.to_numpy()
    trip_of = trips.index.to_numpy()[np.clip(np.searchsorted(trips.to_numpy(), ts, side='right') - 1, 0, None)]
    f0 = frames.loc[t0, EMOTIONS]
    out = f0.groupby(trip_of[t0]).mean()
    out['n_frames'] = f0.groupby(trip_of[t0]).size()
    return out.rename_axis('trip_id')


def driver_phase_table(driver_id, frames: pd.DataFrame, segments: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Таблица 2.5 для одного водителя (длинный формат) и его фон b_e по всем поездкам (пустая таблица,
    если фона мало). b в таблице — фон поездки манёвра, при нехватке кадров — фон водителя."""
    turns = select_maneuvers(segments)
    t0 = baseline_frames_mask(frames, turns)
    baseline = frames.loc[t0, EMOTIONS].mean().rename(driver_id)
    baseline['n_frames'] = int(t0.sum())
    if t0.sum() < MIN_BASELINE_FRAMES:
        return pd.DataFrame(columns=OUTPUT_COLUMNS), baseline
    trip_b = trip_baselines(frames, segments, t0)
    trip_b = trip_b[trip_b['n_frames'] >= MIN_TRIP_BASELINE_FRAMES]

    turns['maneuver_id'] = [f'{driver_id}_{s}' for s in turns['start_ts']]
    wide = phase_means(frames, phase_windows(turns[turns['analyzed']]))
    long = wide.melt(id_vars=['maneuver_id', 'trip_id', 'maneuver_type', 'start_ts', 'end_ts', 'phase',
                              'n_frames', 'coverage', 'angle'],
                     value_vars=EMOTIONS, var_name='emotion', value_name='p_mean')
    tb = trip_b[EMOTIONS].stack().rename('b_trip')  # (trip_id, emotion)
    b_trip = pd.MultiIndex.from_arrays([long['trip_id'], long['emotion']]).map(lambda k: tb.get(k, np.nan))
    long['baseline_source'] = np.where(pd.notna(b_trip), 'trip', 'driver')
    long['baseline'] = np.where(pd.notna(b_trip), b_trip, long['emotion'].map(baseline))
    long['delta'] = long['p_mean'] - long['baseline']
    long['driver_id'] = driver_id
    long = long.rename(columns={'start_ts': 't_start', 'end_ts': 't_end'})
    return long[OUTPUT_COLUMNS], baseline


def aggregate(table: pd.DataFrame, n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Агрегат 2.4 по (тип, фаза, эмоция): среднее по манёврам и 95 % ДИ кластерного бутстрепа по водителям.

    Манёвры одного водителя зависимы, поэтому водители, а не манёвры, — единица ресемплинга.
    delta_rel_mean — относительный вариант (p̄ − b)/b, только для сравнения в тексте (2.3).
    """
    rng = np.random.default_rng(seed)
    table = table.assign(delta_rel=table['delta'] / table['baseline'])
    keys = ['maneuver_type', 'phase', 'emotion']
    # суммы и число манёвров по водителю — из них бутстреп собирает средние без пересчёта по строкам
    per_driver = table.groupby(keys + ['driver_id']).agg(
        p_sum=('p_mean', 'sum'), d_sum=('delta', 'sum'), n=('delta', 'size')).reset_index()
    drivers = table['driver_id'].unique()
    boot_idx = rng.integers(0, len(drivers), size=(n_boot, len(drivers)))
    weights = np.stack([np.bincount(row, minlength=len(drivers)) for row in boot_idx])  # (n_boot, n_drivers)
    driver_pos = {d: i for i, d in enumerate(drivers)}

    rows = []
    for key, g in per_driver.groupby(keys):
        w = weights[:, g['driver_id'].map(driver_pos).to_numpy()]
        n_b = w @ g['n'].to_numpy()
        with np.errstate(invalid='ignore', divide='ignore'):
            p_b = (w @ g['p_sum'].to_numpy()) / n_b
            d_b = (w @ g['d_sum'].to_numpy()) / n_b
        rows.append(dict(zip(keys, key),
                         p_ci_low=np.nanpercentile(p_b, 2.5), p_ci_high=np.nanpercentile(p_b, 97.5),
                         delta_ci_low=np.nanpercentile(d_b, 2.5), delta_ci_high=np.nanpercentile(d_b, 97.5)))
    ci = pd.DataFrame(rows)

    agg = table.groupby(keys).agg(
        n_maneuvers=('maneuver_id', 'nunique'), n_drivers=('driver_id', 'nunique'),
        p_mean=('p_mean', 'mean'), baseline=('baseline', 'mean'),
        delta_mean=('delta', 'mean'), delta_sd=('delta', 'std'), delta_rel_mean=('delta_rel', 'mean'),
    ).reset_index().merge(ci, on=keys)
    order = {'maneuver_type': MANEUVER_TYPES, 'phase': PHASES, 'emotion': EMOTIONS}
    for col, values in order.items():
        agg[col] = pd.Categorical(agg[col], values, ordered=True)
    return agg.sort_values(keys).reset_index(drop=True)

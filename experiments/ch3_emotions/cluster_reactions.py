"""
Глава 3: кластеризация эмоциональных реакций на манёвры (GMM и Fuzzy C-Means).

Запуск из корня репозитория, после run_phases.py (берёт RESULTS_DIR/ch3/phase_deltas.csv):
    python experiments/ch3_emotions/cluster_reactions.py

Сравниваются четыре постановки:
  V0 «как в тексте»: объект — водитель, признаки — средние p_e по 3 фазам (21), признаки с размахом
     < 0,05 отброшены;
  V1: объект — манёвр, признаки — p_e по фазам без учёта фона;
  V2 (предлагаемая): объект — манёвр, признаки — логарифмическое отклонение от фона водителя
     clr(p̄) − clr(b) по фазам; при обучении не больше CAP_PER_DRIVER манёвров на водителя;
  V3: объект — водитель, признаки — средние clr-Δ его манёвров.
Для каждой: силуэт против нулевой модели без кластеров (одна гауссиана с той же ковариацией),
согласие GMM и FCM (ARI), устойчивость к составу водителей (бутстреп по водителям, ARI),
связь кластера с водителем (V Крамера).

Результаты — RESULTS_DIR/ch3/clustering/.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import chi2_contingency
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.emotions import maneuver_phases as mp  # noqa: E402
from run_phases import EMOTION_LABELS, INK, MUTED, PHASE_LABELS, TYPE_LABELS  # noqa: E402,F401 (rcParams)

from config import RESULTS_DIR  # noqa: E402

RESULTS = RESULTS_DIR / "ch3"
# --driver-baseline: Δ от фона водителя по всем его поездкам (как до перехода на фон поездки D′), для сравнения
DRIVER_BASELINE = "--driver-baseline" in sys.argv
# --min-reliability X: порог надёжности признаков типологии (по умолчанию 0,5); результаты — в папку с суффиксом _relX
MIN_RELIABILITY = float(sys.argv[sys.argv.index("--min-reliability") + 1]) if "--min-reliability" in sys.argv else 0.5
OUT_DIR = RESULTS / (("clustering_driver_baseline" if DRIVER_BASELINE else "clustering")
                     + (f"_rel{MIN_RELIABILITY:g}" if MIN_RELIABILITY != 0.5 else ""))
SEED = 42
K_RANGE = range(2, 9)
EPS = 1e-4                 # к вероятностям перед логарифмом
CAP_PER_DRIVER = 150       # манёвров на водителя в обучающей выборке V2 (у 4160 их > 600)
MIN_DRIVER_MANEUVERS = 10  # V0: манёвров в каждой фазе, чтобы средние водителя были надёжны
RANGE_THRESHOLD = 0.05     # V0: порог размаха признака, как в тексте
N_NULL = 10                # повторов нулевой модели на каждое k
N_BOOT = 20                # бутстреп-повторов по водителям
FEATURES = [f'{e}_{p}' for p in mp.PHASES for e in mp.EMOTIONS]


# ---------- алгоритмы ----------

def fuzzy_cmeans(X: np.ndarray, k: int, seed: int, m: float = 2.0, max_iter: int = 300, tol: float = 1e-6):
    """Fuzzy C-Means (Bezdek): центры (k, d) и степени принадлежности (n, k)."""
    rng = np.random.default_rng(seed)
    u = rng.dirichlet(np.ones(k), size=len(X))
    for _ in range(max_iter):
        um = u ** m
        centers = um.T @ X / um.sum(axis=0)[:, None]
        dist = np.fmax(np.linalg.norm(X[:, None, :] - centers[None], axis=2), 1e-12)
        u_new = 1.0 / (dist ** (2 / (m - 1)) * (dist ** (-2 / (m - 1))).sum(axis=1, keepdims=True))
        if np.abs(u_new - u).max() < tol:
            u = u_new
            break
        u = u_new
    return centers, u


class Clusterer:
    """Общий интерфейс GMM и FCM: fit на обучающей выборке, labels для любых объектов."""

    def __init__(self, method: str, k: int, seed: int = SEED):
        self.method, self.k, self.seed = method, k, seed

    def fit(self, X):
        if self.method == 'gmm':
            self.model = GaussianMixture(self.k, covariance_type='full', n_init=5, reg_covar=1e-4,
                                         random_state=self.seed).fit(X)
        else:
            self.centers, _ = fuzzy_cmeans(X, self.k, self.seed)
        return self

    def labels(self, X):
        if self.method == 'gmm':
            return self.model.predict(X)
        return np.linalg.norm(X[:, None, :] - self.centers[None], axis=2).argmin(axis=1)


def silhouette(X, labels):
    return silhouette_score(X, labels) if len(np.unique(labels)) > 1 else np.nan


def null_silhouettes(X, method, k, rng):
    """Силуэт той же процедуры на данных без кластеров: одна гауссиана с теми же средним и ковариацией."""
    mean, cov = X.mean(axis=0), np.cov(X, rowvar=False)
    out = []
    for _ in range(N_NULL):
        Z = rng.multivariate_normal(mean, cov, size=len(X))
        out.append(silhouette(Z, Clusterer(method, k, int(rng.integers(1 << 31))).fit(Z).labels(Z)))
    return np.array(out)


def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    chi2 = chi2_contingency(ct, correction=False)[0]
    return np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))


# ---------- признаки ----------

def clr(p: np.ndarray) -> np.ndarray:
    """Центрированное лог-отношение: вероятности → логарифмы относительно среднего геометрического по эмоциям."""
    lp = np.log(p + EPS)
    return lp - lp.mean(axis=-1, keepdims=True)


def reactions(table: pd.DataFrame) -> pd.DataFrame:
    """Манёвры со всеми тремя фазами: p, b, Δ и clr-Δ по 21 признаку (колонки '<emotion>_<phase>')."""
    wide = table.pivot_table(index=['maneuver_id', 'driver_id', 'maneuver_type'], columns=['phase', 'emotion'],
                             values=['p_mean', 'baseline'])
    wide = wide.dropna()
    out = {}
    for value in ('p_mean', 'baseline'):
        arr = np.stack([wide[value][ph][mp.EMOTIONS].to_numpy() for ph in mp.PHASES], axis=1)  # (n, 3, 7)
        out[value] = arr
    p, b = out['p_mean'], out['baseline']
    flat = lambda a: pd.DataFrame(a.reshape(len(a), -1), index=wide.index, columns=FEATURES)
    return pd.concat({'p': flat(p), 'delta': flat(p - b), 'clr_delta': flat(clr(p) - clr(b))}, axis=1)


def to_driver_baseline(table: pd.DataFrame) -> pd.DataFrame:
    """Заменяет фон поездки на фон водителя (results/driver_baselines.csv) и пересчитывает Δ."""
    b = pd.read_csv(RESULTS / "driver_baselines.csv", dtype={'driver_id': str}).set_index('driver_id')[mp.EMOTIONS]
    b = b.stack().rename('b_driver').rename_axis(['driver_id', 'emotion'])
    t = table.join(b, on=['driver_id', 'emotion'])
    return t.assign(baseline=t['b_driver'], delta=t['p_mean'] - t['b_driver']).drop(columns='b_driver')


def driver_profiles(table: pd.DataFrame) -> pd.DataFrame:
    """V0: средние p_e по фазам на водителя (по всем типам манёвров), только водители с достаточным числом манёвров."""
    counts = table[table['emotion'] == 'neutral'].groupby(['driver_id', 'phase']).size().unstack().min(axis=1)
    keep = counts[counts >= MIN_DRIVER_MANEUVERS].index
    prof = table[table['driver_id'].isin(keep)].pivot_table(index='driver_id', columns=['phase', 'emotion'],
                                                            values='p_mean', aggfunc='mean')
    return pd.DataFrame({f'{e}_{ph}': prof[(ph, e)] for ph in mp.PHASES for e in mp.EMOTIONS})


def balanced_index(drivers: pd.Series, cap: int, rng) -> np.ndarray:
    """Позиции объектов: не больше cap на водителя."""
    pos = []
    for _, idx in pd.Series(np.arange(len(drivers)), index=drivers.to_numpy()).groupby(level=0):
        pos.extend(rng.choice(idx.to_numpy(), size=min(cap, len(idx)), replace=False))
    return np.sort(np.array(pos))


# ---------- оценка одной постановки ----------

def _evaluate_k(name, X, drivers, fit_pos, k, seed) -> list[dict]:
    """Метрики одного k для GMM и FCM (отдельный генератор на k — результат не зависит от порядка)."""
    rng = np.random.default_rng([seed, k])
    Xf = X[fit_pos]
    uniq = np.unique(drivers)
    rows, labels = [], {}
    for method in ('gmm', 'fcm'):
        model = Clusterer(method, k).fit(Xf)
        lab_all = model.labels(X)
        labels[method] = lab_all
        null = null_silhouettes(Xf, method, k, rng)
        # устойчивость: переобучение на бутстреп-выборке водителей, сравнение разметок всех объектов
        aris = []
        for _ in range(N_BOOT):
            chosen = rng.choice(uniq, size=len(uniq), replace=True)
            pos = np.concatenate([fit_pos[drivers[fit_pos] == d] for d in chosen])
            boot = Clusterer(method, k, int(rng.integers(1 << 31))).fit(X[pos])
            aris.append(adjusted_rand_score(lab_all, boot.labels(X)))
        sil = silhouette(Xf, lab_all[fit_pos])
        rows.append(dict(
            variant=name, method=method, k=k, n_objects=len(X), silhouette=sil,
            null_mean=np.nanmean(null), null_p95=np.nanpercentile(null, 95),
            excess=sil - np.nanpercentile(null, 95), stability_ari=np.mean(aris),
            bic=model.model.bic(Xf) if method == 'gmm' else np.nan,
            cramers_v_driver=cramers_v(lab_all, drivers) if len(uniq) < len(drivers) else np.nan,
            min_cluster_share=np.bincount(lab_all, minlength=k).min() / len(lab_all),
        ))
    ari = adjusted_rand_score(labels['gmm'], labels['fcm'])
    for r in rows:
        r['gmm_fcm_ari'] = ari
    return rows


def evaluate(name: str, X: np.ndarray, drivers: np.ndarray, fit_pos: np.ndarray | None) -> pd.DataFrame:
    """Метрики по k и методам. fit_pos — объекты обучения (None — все); силуэт считается на обучающих."""
    fit_pos = np.arange(len(X)) if fit_pos is None else fit_pos
    rows = Parallel(n_jobs=-1)(delayed(_evaluate_k)(name, X, drivers, fit_pos, k, SEED) for k in K_RANGE)
    return pd.DataFrame([r for chunk in rows for r in chunk])


# ---------- типология водителей ----------

N_TYPES = 3
N_BOOT_TYPES = 200      # бутстреп манёвров внутри водителя: насколько уверенно водитель отнесён к типу
# Ключи типов задаются положением центров (name_types), названия и подписи осей — по профилям и нагрузкам варианта.
if DRIVER_BASELINE:
    # фон водителя: эмоционально-агрессивные (ключ reactive) — нейтральное ниже фона, гнев и удивление выше;
    # спокойные (calming) — нейтральное выше фона, грусть ниже; эмоционально-депрессивные (negative) — радость ниже,
    # грусть и страх выше (в первой версии: реактивные / успокаивающиеся / негативная окраска)
    TYPE_NAMES = {'reactive': 'Эмоционально-агрессивные', 'calming': 'Спокойные',
                  'negative': 'Эмоционально-депрессивные'}
    AXIS_LABELS = ("Ось 1: реактивность, усл. ед.  (← нейтральнее фона · ярче фона →)",
                   "Ось 2: окраска, усл. ед.  (← негативная · позитивная →)")
else:
    # фон поездки: ось 1 — радость (все фазы) и удивление выше фона; ось 2 вверх — нейтральное после выше, гнев до/во
    # время и отвращение после ниже. Вовлечённые — радость и раздражение выше; спокойные — раздражение ниже;
    # сдержанные — радость ниже фона
    TYPE_NAMES = {'reactive': 'Вовлеченные', 'calming': 'Спокойные', 'negative': 'Сдержанные'}
    AXIS_LABELS = ("Ось 1: радость при маневрах, усл. ед.  (← ниже фона · выше фона →)",
                   "Ось 2: спокойствие, усл. ед.  (← раздражение · спокойствие →)")
    if MIN_RELIABILITY < 0.5:
        # при пороге 0,4 (11 признаков) ось 1 — нейтральное ниже фона, радость/отвращение выше (45 % — нейтральное);
        # ось 2 вверх — радость выше, гнев/страх/отвращение ниже. Типы те же (32 из 36 водителей), названия прежние
        AXIS_LABELS = ("Ось 1: реактивность, усл. ед.  (← нейтральнее фона · ярче фона →)",
                       "Ось 2: окраска, усл. ед.  (← негативная · позитивная →)")
# Подписи типов в легенде карты: эмоции, по которым тип отличается (средние Δ типа по признакам осей, ↑/↓ — выше/ниже
# фона поездки); пусто — без подписи
TYPE_DESCRIPTIONS = {}
BASELINE_NAME = "фона водителя" if DRIVER_BASELINE else "фона поездки"
if DRIVER_BASELINE and MIN_RELIABILITY == 0.5:
    TYPE_DESCRIPTIONS = {'reactive': 'гнев ↑, удивление ↑, нейтральное ↓',
                         'calming': 'нейтральное ↑, грусть ↓',
                         'negative': 'радость ↓, грусть ↑, страх ↑'}
    TYPE_DESCRIPTIONS_TEXT = {'reactive': 'гнев и удивление выше фона,\nнейтральное ниже',
                              'calming': 'нейтральное выше фона, грусть ниже',
                              'negative': 'радость ниже фона,\nгрусть и страх выше'}
elif not DRIVER_BASELINE and MIN_RELIABILITY < 0.5:
    TYPE_DESCRIPTIONS = {'reactive': 'радость ↑, удивление ↑, нейтральное ↓',
                         'calming': 'нейтральное ↑, гнев ↓',
                         'negative': 'радость ↓'}
    # то же словами, без стрелок — для отдельного варианта рисунка (driver_map_text)
    TYPE_DESCRIPTIONS_TEXT = {'reactive': 'радость и удивление выше фона,\nнейтральное ниже',
                              'calming': 'нейтральное выше фона, гнев ниже',
                              'negative': 'радость ниже фона'}
TYPE_COLORS = {'reactive': "#2a78d6", 'calming': "#eb6834", 'negative': "#1baf7a"}
TYPE_MARKERS = {'reactive': "o", 'calming': "s", 'negative': "^"}


def driver_means(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Средние Δ водителя по 21 признаку, их дисперсии и числа манёвров (водители с достаточным числом манёвров)."""
    counts = table[table['emotion'] == 'neutral'].groupby(['driver_id', 'phase']).size().unstack().min(axis=1)
    t = table[table['driver_id'].isin(counts[counts >= MIN_DRIVER_MANEUVERS].index)]
    t = t.assign(feature=t['emotion'] + '_' + t['phase'])
    g = t.groupby(['driver_id', 'feature'])['delta']
    return g.mean().unstack()[FEATURES], g.var().unstack()[FEATURES], g.size().unstack()[FEATURES]


def shrink(mean: pd.DataFrame, var: pd.DataFrame, n: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Эмпирический Байес: среднее водителя стягивается к общему с весом надёжности τ²/(τ² + σ²/n)."""
    tau2 = (mean.var() - (var / n).mean()).clip(lower=1e-12)
    reliability = tau2 / (tau2 + var / n)
    return mean.mean() + (mean - mean.mean()) * reliability, reliability


class DriverAxes:
    """Две оси различий водителей: PCA по надёжным признакам, знаки осей фиксированы для интерпретации
    (ось 1 > 0 — реактивнее: нейтральное ниже фона; ось 2 > 0 — позитивная окраска: грусть ниже фона)."""

    def fit(self, shrunk: pd.DataFrame, reliability: pd.DataFrame):
        self.features = reliability.mean()[reliability.mean() >= MIN_RELIABILITY].index.tolist()
        self.scaler = StandardScaler().fit(shrunk[self.features])
        X = self.scaler.transform(shrunk[self.features])
        self.pca = PCA().fit(X)
        load = pd.DataFrame(self.pca.components_[:2].T, index=self.features, columns=['axis1', 'axis2'])
        # знак — по корреляции оси со средним Δ эмоции по трём фазам: сами признаки могут не пройти порог надёжности
        scores = self.pca.transform(X)[:, :2]
        neutral = shrunk[[f'neutral_{p}' for p in mp.PHASES]].mean(axis=1).to_numpy()
        sadness = shrunk[[f'sadness_{p}' for p in mp.PHASES]].mean(axis=1).to_numpy()
        self.sign = np.array([-np.sign(np.corrcoef(scores[:, 0], neutral)[0, 1]),
                              -np.sign(np.corrcoef(scores[:, 1], sadness)[0, 1])])
        self.loadings = load * self.sign
        z = self.pca.transform(X)[:, :2] * self.sign
        self.scale = z.std(axis=0)
        return self

    def transform(self, shrunk: pd.DataFrame) -> np.ndarray:
        return self.pca.transform(self.scaler.transform(shrunk[self.features]))[:, :2] * self.sign / self.scale


def parallel_analysis(X: np.ndarray, rng, reps: int = 200) -> pd.DataFrame:
    """Собственные значения PCA против 95-го перцентиля для некоррелированного шума того же размера."""
    null = np.array([PCA().fit(rng.standard_normal(X.shape)).explained_variance_ for _ in range(reps)])
    ev = PCA().fit(X).explained_variance_
    return pd.DataFrame({'component': np.arange(1, len(ev) + 1), 'eigenvalue': ev,
                         'explained_ratio': ev / ev.sum(), 'null_p95': np.percentile(null, 95, axis=0)})


def memberships(Z: np.ndarray, centers: np.ndarray, m: float = 2.0) -> np.ndarray:
    dist = np.fmax(np.linalg.norm(Z[:, None, :] - centers[None], axis=2), 1e-12)
    return 1.0 / (dist ** (2 / (m - 1)) * (dist ** (-2 / (m - 1))).sum(axis=1, keepdims=True))


def name_types(centers: np.ndarray) -> list[str]:
    """Реактивный тип — центр с наибольшей осью 1; из двух остальных «негативная окраска» — с меньшей осью 2."""
    reactive = int(np.argmax(centers[:, 0]))
    rest = sorted([i for i in range(len(centers)) if i != reactive], key=lambda i: -centers[i, 1])
    names = [''] * len(centers)
    names[reactive], names[rest[0]], names[rest[1]] = 'reactive', 'calming', 'negative'
    return names


def bootstrap_types(table, axes: DriverAxes, centers, rng) -> pd.Series:
    """Доля бутстреп-повторов (манёвры водителя с возвращением), в которых водитель попадает в свой тип."""
    t = table.assign(feature=table['emotion'] + '_' + table['phase'])
    mean, var, n = driver_means(table)
    t = t[t['driver_id'].isin(mean.index)]
    by_driver = {d: g for d, g in t.groupby('driver_id')}
    base = memberships(axes.transform(shrink(mean, var, n)[0]), centers).argmax(axis=1)
    hits = np.zeros(len(mean))
    for _ in range(N_BOOT_TYPES):
        parts = []
        for d, g in by_driver.items():
            ids = g['maneuver_id'].unique()
            pick = pd.Series(rng.choice(ids, size=len(ids), replace=True)).value_counts()
            parts.append(g.merge(pick.rename('w'), left_on='maneuver_id', right_index=True))
        b = pd.concat(parts)
        b = b.loc[b.index.repeat(b['w'])]
        gb = b.groupby(['driver_id', 'feature'])['delta']
        bm = gb.mean().unstack().reindex(index=mean.index, columns=FEATURES)
        bv = gb.var().unstack().reindex(index=mean.index, columns=FEATURES)
        bn = gb.size().unstack().reindex(index=mean.index, columns=FEATURES)
        lab = memberships(axes.transform(shrink(bm, bv, bn)[0]), centers).argmax(axis=1)
        hits += lab == base
    return pd.Series(hits / N_BOOT_TYPES, index=mean.index)


def driver_typology(table: pd.DataFrame, rng) -> dict:
    mean, var, n = driver_means(table)
    shrunk, reliability = shrink(mean, var, n)
    axes = DriverAxes().fit(shrunk, reliability)
    pa = parallel_analysis(axes.scaler.transform(shrunk[axes.features]), rng)
    Z = axes.transform(shrunk)
    centers, u = fuzzy_cmeans(Z, N_TYPES, SEED)
    names = name_types(centers)
    order = [names.index(t) for t in TYPE_NAMES]  # порядок как в TYPE_NAMES
    centers, u, names = centers[order], u[:, order], [names[i] for i in order]
    labels = u.argmax(axis=1)
    sil = silhouette(Z, labels)
    null = null_silhouettes(Z, 'fcm', N_TYPES, rng)
    types = pd.DataFrame({'axis1_reactivity': Z[:, 0], 'axis2_positive_tone': Z[:, 1],
                          **{f'membership_{t}': u[:, i] for i, t in enumerate(names)},
                          'type': [names[i] for i in labels]}, index=shrunk.index)
    types['bootstrap_same_type'] = bootstrap_types(table, axes, centers, rng)
    profile = shrunk.groupby(types['type']).mean().reindex(names)
    summary = dict(n_drivers=len(types), features_used=len(axes.features), silhouette=sil,
                   null_mean=np.nanmean(null), null_p95=np.nanpercentile(null, 95),
                   share_uncertain=float((u.max(axis=1) < 0.6).mean()),
                   median_bootstrap_same_type=float(types['bootstrap_same_type'].median()))
    return dict(types=types, profile=profile, loadings=axes.loadings, parallel=pa, centers=centers,
                summary=summary, reliability=reliability.mean())


def plot_driver_map(types: pd.DataFrame, centers: np.ndarray, path: Path, descriptions: dict | None = None):
    """Водители на двух осях, цвет и маркер — тип, прозрачность — степень принадлежности.
    descriptions — подписи типов в легенде (по умолчанию TYPE_DESCRIPTIONS со стрелками ↑/↓)."""
    arrows = descriptions is None
    descriptions = TYPE_DESCRIPTIONS if arrows else descriptions
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.axhline(0, color=GRID_C, lw=0.8, zorder=0)
    ax.axvline(0, color=GRID_C, lw=0.8, zorder=0)
    for t, name in TYPE_NAMES.items():
        g = types[types['type'] == t]
        alpha = 0.35 + 0.65 * (g[f'membership_{t}'] - 1 / N_TYPES) / (1 - 1 / N_TYPES)
        colors = [matplotlib.colors.to_rgba(TYPE_COLORS[t], a) for a in alpha.clip(0.35, 1)]
        ax.scatter(g['axis1_reactivity'], g['axis2_positive_tone'], s=90, c=colors, marker=TYPE_MARKERS[t],
                   edgecolors="white", linewidths=0.8, label=f"{name} ({len(g)})" + (f"\n{descriptions[t]}" if t in descriptions else ""),
                   zorder=3)
    ax.scatter(centers[:, 0], centers[:, 1], s=160, marker="+", color=INK, lw=1.8, zorder=4, label="Центры типов")
    ax.set_xlabel(AXIS_LABELS[0])
    ax.set_ylabel(AXIS_LABELS[1])
    # прозрачность — степень принадлежности к своему типу: отдельный блок легенды серыми маркерами
    handles, labels = ax.get_legend_handles_labels()
    # маркеры типов в легенде — полным цветом (иначе берётся прозрачность первой точки типа)
    handles[:len(TYPE_NAMES)] = [plt.Line2D([], [], ls="none", marker=TYPE_MARKERS[t], ms=10, mec="white",
                                            mfc=TYPE_COLORS[t]) for t in TYPE_NAMES]
    if descriptions and arrows:
        handles.insert(len(TYPE_NAMES), plt.Line2D([], [], ls="none"))
        labels.insert(len(TYPE_NAMES), f"↑ / ↓ — выше / ниже {BASELINE_NAME}")
    handles.append(plt.Line2D([], [], ls="none"))
    labels.append("Принадлежность к кластеру:")
    for u in (1.0, 0.7, 0.4):
        a = 0.35 + 0.65 * (u - 1 / N_TYPES) / (1 - 1 / N_TYPES)
        handles.append(plt.Line2D([], [], ls="none", marker="o", ms=9, mec="white",
                                  mfc=matplotlib.colors.to_rgba(MUTED, min(max(a, 0.35), 1))))
        labels.append(f"  {u:.1f}".replace('.', ','))
    ax.legend(handles, labels, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=12)
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace('.', ',').replace('-', '−')))
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------- рисунки ----------

GRID_C = "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#184f95", "#f0efec", "#b8322f"])


def plot_profiles(profile: pd.DataFrame, titles: list[str], path: Path):
    """Тепловые карты Δ̄ (эмоция × фаза) по группам, общая симметричная шкала; profile — строка на группу."""
    k = len(profile)
    vmax = np.abs(profile[FEATURES].to_numpy(dtype=float)).max()
    fig, axes = plt.subplots(1, k, figsize=(3.6 * k + 1.2, 4.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, title, (_, row) in zip(axes, titles, profile.iterrows()):
        mat = row[FEATURES].to_numpy(dtype=float).reshape(len(mp.PHASES), len(mp.EMOTIONS)).T  # эмоции × фазы
        im = ax.imshow(mat, cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, f"{v:+.3f}".replace('.', ',').replace('-', '−'), ha="center", va="center", fontsize=10,
                    color="white" if abs(v) > 0.6 * vmax else INK)
        ax.set_xticks(range(len(mp.PHASES)), [PHASE_LABELS[p] for p in mp.PHASES])
        ax.set_title(title, color=INK, loc="left", fontsize=13)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks(range(len(mp.EMOTIONS)), [EMOTION_LABELS[e] for e in mp.EMOTIONS])
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("Отклонение от фона, Δ")
    cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace('.', ',').replace('-', '−')))
    cbar.outline.set_visible(False)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_silhouette_vs_null(metrics: pd.DataFrame, path: Path):
    """Силуэт по k против 95-го перцентиля нулевой модели, по постановкам и методам."""
    variants = metrics['variant'].unique()
    fig, axes = plt.subplots(1, len(variants), figsize=(4.4 * len(variants), 3.8), sharey=True)
    style = {'gmm': dict(color="#2a78d6", marker="o", ls="-", label="GMM"),
             'fcm': dict(color="#eb6834", marker="s", ls="--", label="FCM")}
    for ax, v in zip(np.atleast_1d(axes), variants):
        for method, st in style.items():
            m = metrics[(metrics['variant'] == v) & (metrics['method'] == method)]
            ax.plot(m['k'], m['silhouette'], lw=2, ms=6, mec="white", **st)
            ax.plot(m['k'], m['null_p95'], color=st['color'], lw=1, ls=":", label=f"{st['label']}: нулевая модель, 95 %")
        ax.set_title(v, color=INK, loc="left")
        ax.set_xlabel("Число кластеров k")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda val, _: f"{val:g}".replace('.', ',').replace('-', '−')))
    np.atleast_1d(axes)[0].set_ylabel("Коэффициент силуэта")
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=10, loc="upper right")
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------- запуск ----------

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    table = pd.read_csv(RESULTS / "phase_deltas.csv", dtype={'driver_id': str})
    if DRIVER_BASELINE:
        table = to_driver_baseline(table)

    # V0 — как в тексте: водители, сырые p, отсев по размаху, стандартизация
    prof = driver_profiles(table)
    kept = prof.columns[(prof.max() - prof.min()) >= RANGE_THRESHOLD]
    X0 = StandardScaler().fit_transform(prof[kept])
    m0 = evaluate("V0: водители, p, отсев 0,05", X0, prof.index.to_numpy(), None)

    react = reactions(table)
    drivers = react.index.get_level_values('driver_id').to_numpy()
    fit_pos = balanced_index(pd.Series(drivers), CAP_PER_DRIVER, rng)

    X1 = StandardScaler().fit(react['p'].iloc[fit_pos]).transform(react['p'])
    m1 = evaluate("V1: маневры, p без фона", X1, drivers, fit_pos)

    scaler = StandardScaler().fit(react['clr_delta'].iloc[fit_pos])
    X2 = scaler.transform(react['clr_delta'])
    m2 = evaluate("V2: маневры, clr-Δ от фона", X2, drivers, fit_pos)

    # V3: водители, средние clr-Δ (как V0, но относительно фона и без отсева)
    prof_d = react['clr_delta'].groupby(level='driver_id').mean().loc[prof.index]
    X3 = StandardScaler().fit_transform(prof_d)
    m3 = evaluate("V3: водители, clr-Δ от фона", X3, prof_d.index.to_numpy(), None)

    metrics = pd.concat([m0, m1, m2, m3], ignore_index=True)
    # BIC одной гауссианы (k = 1): нужен ли вообще больше чем один компонент
    for name, X, pos in [(m0.variant[0], X0, None), (m1.variant[0], X1, fit_pos), (m2.variant[0], X2, fit_pos),
                         (m3.variant[0], X3, None)]:
        Xf = X if pos is None else X[pos]
        bic1 = GaussianMixture(1, covariance_type='full', reg_covar=1e-4, random_state=SEED).fit(Xf).bic(Xf)
        metrics.loc[metrics['variant'] == name, 'bic_k1'] = bic1
    metrics.to_csv(OUT_DIR / "metrics_by_k.csv", index=False)
    plot_silhouette_vs_null(metrics, OUT_DIR / "silhouette_vs_null")

    typ = driver_typology(table, rng)
    typ['types'].round(4).to_csv(OUT_DIR / "driver_types.csv")
    typ['loadings'].round(4).to_csv(OUT_DIR / "driver_axes_loadings.csv")
    typ['parallel'].round(4).to_csv(OUT_DIR / "driver_axes_parallel_analysis.csv", index=False)
    pd.Series(typ['summary']).to_csv(OUT_DIR / "driver_types_summary.csv", header=['value'])
    plot_driver_map(typ['types'], typ['centers'], OUT_DIR / "driver_map")
    if TYPE_DESCRIPTIONS:
        plot_driver_map(typ['types'], typ['centers'], OUT_DIR / "driver_map_text", TYPE_DESCRIPTIONS_TEXT)
    plot_profiles(typ['profile'], [f"{TYPE_NAMES[t]} ({(typ['types']['type'] == t).sum()})" for t in TYPE_NAMES],
                  OUT_DIR / "driver_type_profiles")

    pd.set_option('display.width', 220)
    print(pd.Series(typ['summary']).round(3).to_string())
    print(typ['parallel'].head(4).round(2).to_string(index=False))
    print(typ['loadings'].round(2).sort_values('axis1').to_string())
    print(typ['types'].round(2).sort_values('type').to_string())
    print(f"V0: водителей {len(prof)}, признаков после отсева {len(kept)} из 21: {list(kept)}")
    print(f"V1/V2: манёвров {len(react)}, в обучении {len(fit_pos)}, водителей {len(np.unique(drivers))}")
    print(metrics.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""
Строит ряд угловой скорости ω (gr_z) для каждой поездки из
EVAL_RAW_DIR/<trip_start>_<driver_id>.csv (config.py)

Код трансформации не меняем, просто импортируем TripManeuverDataAggregator.
Результат — OMEGA_DIR/<driver_id>/<trip_start>.csv
Плюс сводка по покрытию размеченных манёвров сохраняется в
EVAL_DIR/coverage_report.csv
"""
import sys
import traceback
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.maneuvers.trip_maneuver_data_aggregator import TripManeuverDataAggregator, InvalidSpeedValues

from config import EVAL_DIR, EVAL_RAW_DIR as RAW_DATA_DIR, LABELS_PATH, OMEGA_DIR

EXCLUDE_TYPES = {"left_line_change", "right_line_change"}


def load_labels() -> pd.DataFrame:
    df = pd.read_csv(LABELS_PATH)
    df = df[~df["maneuver_type"].isin(EXCLUDE_TYPES)]
    df = df[df["maneuver_end"] > df["maneuver_start"]]  # drop the known malformed row
    return df


def main():
    labels = load_labels()
    trips = labels[["driver_id", "trip_start"]].drop_duplicates().sort_values(["driver_id", "trip_start"])
    print(f"Нужно поездок (после фильтра line_change/брака): {len(trips)}")

    transformer = TripManeuverDataAggregator()
    rows_log = []

    for _, t in trips.iterrows():
        driver_id = int(t["driver_id"])
        trip_start = int(t["trip_start"])
        raw_path = RAW_DATA_DIR / f"{trip_start}_{driver_id}.csv"

        if not raw_path.exists():
            rows_log.append({"driver_id": driver_id, "trip_start": trip_start,
                              "status": "missing_raw_file", "n_rows": 0,
                              "omega_start": None, "omega_end": None, "error": ""})
            continue

        raw = pd.read_csv(raw_path)
        status, error = "ok", ""
        omega_start = omega_end = None
        n_rows = 0
        try:
            transformed = transformer.transform(raw[["latitude", "longitude", "speed", "datetime"]].copy())
            out_dir = OMEGA_DIR / str(driver_id)
            out_dir.mkdir(parents=True, exist_ok=True)
            transformed.to_csv(out_dir / f"{trip_start}.csv", index=True, index_label="index")
            n_rows = len(transformed)
            omega_start = int(transformed["datetime"].iloc[0])
            omega_end = int(transformed["datetime"].iloc[-1])
        except InvalidSpeedValues as ex:
            status, error = "skipped_invalid_speed", str(ex)
        except Exception as ex:
            status, error = "error", f"{ex}\n{traceback.format_exc()}"

        rows_log.append({"driver_id": driver_id, "trip_start": trip_start,
                          "status": status, "n_rows": n_rows,
                          "omega_start": omega_start, "omega_end": omega_end, "error": error[:300]})

    log_df = pd.DataFrame(rows_log)
    log_path = EVAL_DIR / "trips_log.csv"
    log_df.to_csv(log_path, index=False)
    print(log_df["status"].value_counts())
    print(f"\nЛог поездок: {log_path}")

    # --- Покрытие размеченных манёвров ---
    cov_rows = []
    for _, r in labels.iterrows():
        driver_id = int(r["driver_id"])
        trip_start = int(r["trip_start"])
        ms, me = int(r["maneuver_start"]), int(r["maneuver_end"])

        trip_log = log_df[(log_df["driver_id"] == driver_id) & (log_df["trip_start"] == trip_start)]
        if trip_log.empty or trip_log.iloc[0]["status"] != "ok":
            covered = False
            reason = trip_log.iloc[0]["status"] if not trip_log.empty else "no_trip_row"
        else:
            os_, oe_ = trip_log.iloc[0]["omega_start"], trip_log.iloc[0]["omega_end"]
            covered = (os_ <= ms) and (oe_ >= me)
            reason = "ok" if covered else f"out_of_range(omega=[{os_},{oe_}])"

        cov_rows.append({
            "driver_id": driver_id, "trip_start": trip_start,
            "maneuver_type": r["maneuver_type"], "maneuver_start": ms, "maneuver_end": me,
            "duration_sec": (me - ms) / 1000, "covered": covered, "reason": reason,
        })

    cov_df = pd.DataFrame(cov_rows)
    cov_path = EVAL_DIR / "coverage_report.csv"
    cov_df.to_csv(cov_path, index=False)

    print(f"\nВсего размеченных манёвров (без line_change/брака): {len(cov_df)}")
    print(f"Покрыто рядом ω целиком: {cov_df['covered'].sum()} / {len(cov_df)}")
    print(f"Отчёт по покрытию: {cov_path}")
    print()
    print("По водителям:")
    print(cov_df.groupby("driver_id")["covered"].agg(["sum", "count"]))
    print()
    print("Не покрытые (если есть) — причины:")
    print(cov_df[~cov_df["covered"]]["reason"].value_counts())


if __name__ == "__main__":
    main()

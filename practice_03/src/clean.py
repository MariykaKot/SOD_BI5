from pathlib import Path
import json
import pandas as pd
import numpy as np

APP_ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = APP_ROOT / "data" / "raw" / "citibike_202401_teaching_raw.csv"
PROCESSED_DIR = APP_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

COORDINATE_COLUMNS = ["start_lat", "start_lng", "end_lat", "end_lng"]
STATION_ID_COLUMNS = ["start_station_id", "end_station_id"]
EXPECTED_RIDEABLE_TYPES = {"classic_bike", "electric_bike"}
EXPECTED_MEMBER_TYPES = {"member", "casual"}

def log_step(journal, step, before, after, decision):
    journal.append({
        "step": step,
        "rows_before": before,
        "rows_after": after,
        "rows_removed": before - after,
        "decision": decision,
    })

def convert_types(df, journal):
    before = len(df)
    out = df.copy()
    for col in ["started_at", "ended_at"]:
        old_na = out[col].isna()
        out[col] = pd.to_datetime(out[col], errors="coerce")
        if (out[col].isna() & ~old_na).any():
            raise ValueError(f"Ошибка парсинга даты в {col}")
    for col in COORDINATE_COLUMNS:
        old_na = out[col].isna()
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if (out[col].isna() & ~old_na).any():
            raise ValueError(f"Ошибка парсинга координаты в {col}")
    for col in STATION_ID_COLUMNS:
        out[col] = out[col].astype("string")
    log_step(journal, "01_convert_types", before, len(out),
             "Даты и координаты преобразованы; ID сохранены строками; ошибки парсинга не скрыты.")
    return out

def drop_exact_duplicates(df, journal):
    before = len(df)
    out = df.drop_duplicates().copy()
    log_step(journal, "02_drop_exact_duplicates", before, len(out),
             "Удалены только полные копии строк.")
    return out

def add_duration(df, journal):
    before = len(df)
    out = df.copy()
    out["duration_sec"] = (out["ended_at"] - out["started_at"]).dt.total_seconds()
    out["duration_minutes"] = out["duration_sec"] / 60.0
    log_step(journal, "03_add_duration", before, len(out),
             "Длительность вычислена из меток времени.")
    return out

def drop_impossible_durations(df, journal):
    before = len(df)
    out = df[df["duration_sec"] > 0].copy()
    log_step(journal, "04_drop_impossible_durations", before, len(out),
             "Удалены только длительности <= 0.")
    return out

def handle_missing_locations(df, journal):
    before = len(df)
    out = df.copy()
    out["start_location_missing"] = out[["start_station_id", "start_station_name", "start_lat", "start_lng"]].isna().any(axis=1)
    out["end_location_missing"] = out[["end_station_id", "end_station_name", "end_lat", "end_lng"]].isna().any(axis=1)
    out["start_station_name"] = out["start_station_name"].fillna("unknown")
    out["end_station_name"] = out["end_station_name"].fillna("unknown")
    out["has_complete_coordinates"] = out[COORDINATE_COLUMNS].notna().all(axis=1)
    log_step(journal, "05_handle_missing_locations", before, len(out),
             "Поездки сохранены; пропуски помечены; координаты не имитированы.")
    return out

def add_time_and_ride_features(df, journal):
    before = len(df)
    out = df.copy()
    out["start_date"] = out["started_at"].dt.strftime("%Y-%m-%d")
    out["start_hour"] = out["started_at"].dt.hour
    out["start_weekday"] = out["started_at"].dt.weekday
    out["is_weekend"] = out["start_weekday"].isin([5, 6])
    out["is_long_ride"] = out["duration_sec"] > 24 * 3600
    out["is_same_station"] = (
        out["start_station_id"].notna() &
        out["end_station_id"].notna() &
        (out["start_station_id"] == out["end_station_id"])
    )
    log_step(journal, "06_add_time_and_ride_features", before, len(out),
             "Добавлены время, длинная поездка и возврат на ту же станцию.")
    return out

def add_straight_distance(df, journal):
    before = len(df)
    out = df.copy()
    lat1 = np.radians(out["start_lat"].to_numpy(dtype=float))
    lon1 = np.radians(out["start_lng"].to_numpy(dtype=float))
    lat2 = np.radians(out["end_lat"].to_numpy(dtype=float))
    lon2 = np.radians(out["end_lng"].to_numpy(dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    out["straight_distance_km"] = 6371.0088 * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    out.loc[~out["has_complete_coordinates"], "straight_distance_km"] = np.nan
    log_step(journal, "07_add_straight_distance", before, len(out),
             "Haversine по координатам; при пропусках расстояние остаётся NaN; дорожная сеть не моделируется.")
    return out

def validate(df, journal):
    before = len(df)
    assert df["ride_id"].notna().all(), "Есть пустой ride_id"
    assert df["ride_id"].is_unique, "ride_id не уникален"
    assert df[["started_at", "ended_at", "rideable_type", "member_casual"]].notna().all().all(), "Есть пропуски в ключевых полях"
    assert (df["duration_sec"] > 0).all(), "Есть duration_sec <= 0"
    assert set(df["rideable_type"].dropna().unique()).issubset(EXPECTED_RIDEABLE_TYPES), "Неожиданные типы велосипедов"
    assert set(df["member_casual"].dropna().unique()).issubset(EXPECTED_MEMBER_TYPES), "Неожиданные типы пользователей"
    coords = df[COORDINATE_COLUMNS].dropna()
    assert coords["start_lat"].between(40.5, 41.0).all(), "start_lat вне bounding box"
    assert coords["start_lng"].between(-74.3, -73.7).all(), "start_lng вне bounding box"
    assert coords["end_lat"].between(40.5, 41.0).all(), "end_lat вне bounding box"
    assert coords["end_lng"].between(-74.3, -73.7).all(), "end_lng вне bounding box"
    assert (df["straight_distance_km"].dropna() >= 0).all(), "Отрицательное расстояние"
    log_step(journal, "08_validate", before, len(df),
             "Пройдены проверки ключа, полей, длительности, категорий и координат.")
    return df

def main():
    raw = pd.read_csv(RAW_PATH, dtype=str)
    journal = []
    clean = (
        raw.copy()
        .pipe(convert_types, journal)
        .pipe(drop_exact_duplicates, journal)
        .pipe(add_duration, journal)
        .pipe(drop_impossible_durations, journal)
        .pipe(handle_missing_locations, journal)
        .pipe(add_time_and_ride_features, journal)
        .pipe(add_straight_distance, journal)
        .pipe(validate, journal)
    )
    journal_df = pd.DataFrame(journal)
    clean_path = PROCESSED_DIR / "citibike_clean.csv"
    journal_path = PROCESSED_DIR / "cleaning_journal.csv"
    report_path = PROCESSED_DIR / "quality_report.json"
    clean.to_csv(clean_path, index=False)
    journal_df.to_csv(journal_path, index=False)
    report = {
        "source_file": str(RAW_PATH.name),
        "rows_raw": int(len(raw)),
        "rows_clean": int(len(clean)),
        "ride_id_unique": bool(clean["ride_id"].is_unique),
        "start_location_missing": int(clean["start_location_missing"].sum()),
        "end_location_missing": int(clean["end_location_missing"].sum()),
        "long_rides_over_24h": int(clean["is_long_ride"].sum()),
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Готово: {len(raw)} -> {len(clean)} строк")
    print(f"Файлы: {clean_path}, {journal_path}, {report_path}")

if __name__ == "__main__":
    main()

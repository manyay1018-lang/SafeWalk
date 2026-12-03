"""Spark batch aggregation for environmental reports; results are admin-only data."""
from __future__ import annotations

import csv
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DB = Path(os.getenv("SAFEWALK_DB", "datasets/processed/safewalk.db"))
OUTPUT = Path(os.getenv("SAFEWALK_ANALYTICS_DIR", "outputs"))


def ensure_analytics_tables(db: sqlite3.Connection) -> None:
    db.executescript("""
      CREATE TABLE IF NOT EXISTS analytics_category(category TEXT PRIMARY KEY,reports INTEGER,mean_severity REAL);
      CREATE TABLE IF NOT EXISTS analytics_daily(observed_day TEXT PRIMARY KEY,reports INTEGER);
      CREATE TABLE IF NOT EXISTS analytics_hourly(observed_hour INTEGER PRIMARY KEY,reports INTEGER);
      CREATE TABLE IF NOT EXISTS analytics_grid(lat_cell REAL,lon_cell REAL,reports INTEGER,mean_severity REAL,PRIMARY KEY(lat_cell,lon_cell));
      CREATE TABLE IF NOT EXISTS analytics_metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    """)


def load_rows(db_path: Path = DB) -> list[tuple]:
    with closing(sqlite3.connect(db_path)) as db:
        return db.execute(
            "SELECT category,severity,latitude,longitude,observed_at,created_at,verification_status "
            "FROM reports WHERE observation_kind='environmental' AND verification_status!='rejected'"
        ).fetchall()


def main() -> None:
    if not DB.exists():
        raise SystemExit("No local report database yet. Start the API and submit reports first.")
    rows = load_rows()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT / f"{DB.stem}_environmental_reports_for_spark.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["category", "severity", "latitude", "longitude", "observed_at", "created_at", "verification_status"])
        writer.writerows(rows)

    if not rows:
        published_at=datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(DB)) as db:
            ensure_analytics_tables(db)
            for table in ("analytics_category","analytics_daily","analytics_hourly","analytics_grid"):
                db.execute("DELETE FROM "+table)
            db.execute("INSERT INTO analytics_metadata VALUES('published_at',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",(published_at,))
            db.execute("INSERT INTO analytics_metadata VALUES('meaning',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",("No eligible environmental reports were available at batch time; no safety conclusion is implied.",))
            db.commit()
        print("No eligible environmental reports; empty analytics were published.")
        return

    try:
        from pyspark.sql import SparkSession
        from pyspark.sql.functions import avg, coalesce, col, count, date_format, floor, hour, to_timestamp
    except ImportError as exc:
        raise SystemExit("PySpark is not installed. CSV export was saved; install the documented Spark requirements to process and publish aggregates.") from exc

    spark = SparkSession.builder.appName("SafeWalkReportAggregation").getOrCreate()
    try:
        reports = spark.read.option("header", True).option("inferSchema", True).csv(str(csv_path))
        clean = reports.dropna(subset=["category", "severity", "latitude", "longitude", "created_at"]).filter("severity BETWEEN 1 AND 5")
        category = clean.groupBy("category").agg(count("*").alias("reports"), avg("severity").alias("mean_severity"))
        event_time=coalesce(to_timestamp("observed_at"),to_timestamp("created_at"))
        daily = clean.withColumn("observed_day", date_format(event_time, "yyyy-MM-dd")).groupBy("observed_day").agg(count("*").alias("reports"))
        hourly = clean.withColumn("observed_hour", hour(event_time)).groupBy("observed_hour").agg(count("*").alias("reports"))
        grid = clean.withColumn("lat_cell", floor(col("latitude") * 100) / 100).withColumn("lon_cell", floor(col("longitude") * 100) / 100).groupBy("lat_cell", "lon_cell").agg(count("*").alias("reports"), avg("severity").alias("mean_severity"))

        published_at = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(DB)) as db:
            ensure_analytics_tables(db)
            for table in ("analytics_category", "analytics_daily", "analytics_hourly", "analytics_grid"):
                db.execute(f"DELETE FROM {table}")
            db.executemany("INSERT INTO analytics_category VALUES(?,?,?)", [(r["category"],r["reports"],r["mean_severity"]) for r in category.collect()])
            db.executemany("INSERT INTO analytics_daily VALUES(?,?)", [(r["observed_day"],r["reports"]) for r in daily.collect()])
            db.executemany("INSERT INTO analytics_hourly VALUES(?,?)", [(r["observed_hour"],r["reports"]) for r in hourly.collect()])
            db.executemany("INSERT INTO analytics_grid VALUES(?,?,?,?)", [(r["lat_cell"],r["lon_cell"],r["reports"],r["mean_severity"]) for r in grid.collect()])
            db.execute("INSERT INTO analytics_metadata VALUES('published_at',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (published_at,))
            db.execute("INSERT INTO analytics_metadata VALUES('meaning',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", ("Aggregated submitted environmental observations; not a crime or safety prediction.",))
        print(f"Rows: input={reports.count()}, valid={clean.count()}; aggregates published to {DB} at {published_at}.")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()

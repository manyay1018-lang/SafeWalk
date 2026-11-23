"""Spark batch aggregation of locally stored community reports."""
from pathlib import Path
import os

from pyspark.sql import SparkSession
from pyspark.sql.functions import avg, count, date_format, to_timestamp

DB = Path(os.getenv("SAFEWALK_DB", "datasets/processed/safewalk.db"))


def main() -> None:
    if not DB.exists():
        raise SystemExit("No local report database yet. Start the API and submit reports first.")
    # SQLite JDBC is deliberately not bundled. Export is performed with Python's standard library.
    import sqlite3
    csv_path=Path("outputs") / f"{DB.stem}_reports_for_spark.csv"
    csv_path.parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(DB) as db, csv_path.open("w",encoding="utf-8",newline="") as out:
        import csv
        writer=csv.writer(out); writer.writerow(["category","severity","latitude","longitude","created_at","observation_kind"])
        writer.writerows(db.execute("SELECT category,severity,latitude,longitude,created_at,observation_kind FROM reports"))
    spark=SparkSession.builder.appName("SafeWalkReportAggregation").getOrCreate()
    reports=spark.read.option("header",True).option("inferSchema",True).csv(str(csv_path))
    clean=reports.dropna(subset=["category","severity","latitude","longitude"]).filter("severity BETWEEN 1 AND 5")
    clean.groupBy("category").agg(count("*").alias("reports"),avg("severity").alias("mean_severity")).orderBy("reports",ascending=False).show(truncate=False)
    clean.withColumn("observed_day",date_format(to_timestamp("created_at"),"yyyy-MM-dd")).groupBy("observed_day").count().orderBy("observed_day").show()
    print(f"Rows: input={reports.count()}, valid={clean.count()}; values are community observations, not crime labels.")
    spark.stop()


if __name__ == "__main__":
    main()

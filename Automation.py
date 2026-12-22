"""Optional CSV import. The default only validates the local file."""
import argparse
import subprocess
from pathlib import Path

from data_source import CSV, TABLE, database, read_csv, split_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=CSV)
    parser.add_argument("--mysql", action="store_true", help="Load into a local MySQL table")
    parser.add_argument("--replace", action="store_true", help="Replace the existing table")
    parser.add_argument("--dbt-project", type=Path, help="Optional external dbt project directory")
    args = parser.parse_args()
    if (args.replace or args.dbt_project) and not args.mysql:
        parser.error("--replace and --dbt-project require --mysql")
    if args.dbt_project and not (args.dbt_project / "dbt_project.yml").is_file():
        parser.error("Missing dbt_project.yml")
    frame = read_csv(args.csv)
    split_data(frame)
    print(f"Validated {len(frame)} rows, {frame['patient_id'].nunique()} distinct IDs.")
    if not args.mysql:
        return
    engine = database()
    try:
        with engine.begin() as connection:
            frame.to_sql(TABLE, connection, if_exists="replace" if args.replace else "fail", index=False)
    finally:
        engine.dispose()
    if args.dbt_project:
        subprocess.run(["dbt", "run"], cwd=args.dbt_project, check=True)


if __name__ == "__main__":
    main()

"""
Script that creates a SQLite db with the table "files" that consists of the catalog.csv data.
Also if the script picks up the "split.csv" file (apparently coming later??), it makes a second table for the splits.
So currently it only creates a table for the catalog.
"""
import argparse
import sqlite3
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--catalog", type=Path, default=Path("dataset/clean/catalog.csv"))
    p.add_argument("--split", type=Path, default=Path("dataset/split.csv"))
    p.add_argument("--db", type=Path, default=Path("dataset/catalog.db"))
    args = p.parse_args()

    args.db.unlink(missing_ok=True)
    with sqlite3.connect(args.db) as con:
        files = pd.read_csv(args.catalog)  # if the cell is empty then the field becomes NULL
        files.to_sql("files", con, index=False)
        con.execute("CREATE UNIQUE INDEX files_filename ON files (filename)")
        print(f"files: {len(files)} rows")

        if args.split.exists():
            split = pd.read_csv(args.split)
            split.to_sql("split", con, index=False)
            con.execute("CREATE INDEX split_filename ON split (filename)")
            print(f"split: {len(split)} rows")
        else:
            print(f"split: skipped, {args.split} does not exist yet")
    print(f"Built {args.db}")


if __name__ == "__main__":
    main()

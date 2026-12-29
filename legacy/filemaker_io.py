"""
Reader for the liver tru-cut FileMaker database.

The clinical source of truth for this project is a FileMaker Pro database at
    K:\\liver-tru-cut-medical\\data\\liver_tru_cut_medical.fmp12
This module exposes two ways to get its contents into a pandas DataFrame.

1. Exported file (preferred for reproducible batch runs)
--------------------------------------------------------
    Export the relevant table from FileMaker Pro once:
        File > Export Records... > choose .xlsx or .csv
        save under K:\\liver-tru-cut-medical\\data\\
    Then in Python:
        from filemaker_io import read_export
        df = read_export(r"K:\\liver-tru-cut-medical\\data\\cases.xlsx")

    Zero infra required - only pandas + openpyxl (already in requirements.txt).

2. Live ODBC connection
-----------------------
    Prerequisites (one-time):
      - FileMaker Pro installed and the .fmp12 file OPEN in it
      - File > Sharing > Enable ODBC/JDBC Access is turned ON
      - The FileMaker ODBC driver is installed (bundled with FileMaker Pro)
      - pip install pyodbc   (not in requirements.txt; opt-in)

    Then in Python:
        from filemaker_io import list_tables_odbc, read_odbc
        list_tables_odbc(uid="admin", pwd="...")
        df = read_odbc("SELECT * FROM cases", uid="admin", pwd="...")

Schema discovery
----------------
The schema of liver_tru_cut_medical.fmp12 is not documented in this repo.
Use `list_tables_odbc()` for live discovery, or open the file in FileMaker Pro
and inspect layouts. When adding domain-specific loaders later (e.g. a function
that maps slide filename -> diagnosis), build them on top of `read_export`
or `read_odbc` rather than duplicating the connection logic.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd


# --- Defaults ---------------------------------------------------------------

DEFAULT_DB_PATH = Path(r"K:\liver-tru-cut-medical\data\liver_tru_cut_medical.fmp12")
DEFAULT_DATA_ROOT = Path(r"K:\liver-tru-cut-medical\data")

# FileMaker's ODBC driver registers under this name on Windows.
# Override via the `driver=` kwarg on connect helpers if yours differs.
DEFAULT_ODBC_DRIVER = "FileMaker ODBC"

# FileMaker ODBC uses the *filename without extension* as the database name.
DEFAULT_ODBC_DATABASE = DEFAULT_DB_PATH.stem  # "liver_tru_cut_medical"


# --- Path 1: exported file --------------------------------------------------

def read_export(
    path: str | os.PathLike,
    *,
    sheet_name: str | int | None = 0,
    **read_kwargs: Any,
) -> pd.DataFrame:
    """
    Load a FileMaker table exported to .csv / .tsv / .xlsx / .xls.

    Args:
        path: Path to the exported file.
        sheet_name: For Excel files, which sheet to read (default: first sheet).
            Pass None to get a dict of all sheets.
        **read_kwargs: Forwarded to the underlying pandas reader
            (`read_csv` or `read_excel`).

    Raises:
        FileNotFoundError: If `path` does not exist.
        ValueError: If the file extension is not recognised.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Export file not found: {p}")

    suffix = p.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(p, **read_kwargs)
    if suffix == ".tsv":
        return pd.read_csv(p, sep="\t", **read_kwargs)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(p, sheet_name=sheet_name, **read_kwargs)

    raise ValueError(
        f"Unsupported export format: {suffix!r}. "
        "Export the table from FileMaker as .csv, .tsv, or .xlsx."
    )


# --- Path 2: live ODBC ------------------------------------------------------

def _build_connstr(
    *,
    dsn: str | None,
    driver: str,
    server: str,
    database: str,
    uid: str,
    pwd: str,
) -> str:
    if dsn:
        return f"DSN={dsn};UID={uid};PWD={pwd}"
    return (
        f"DRIVER={{{driver}}};"
        f"SERVER={server};"
        f"DATABASE={database};"
        f"UID={uid};"
        f"PWD={pwd}"
    )


def _connect(
    *,
    dsn: str | None = None,
    driver: str = DEFAULT_ODBC_DRIVER,
    server: str = "localhost",
    database: str = DEFAULT_ODBC_DATABASE,
    uid: str = "",
    pwd: str = "",
):
    try:
        import pyodbc  # lazy - keeps export path usable without pyodbc installed
    except ImportError as exc:
        raise RuntimeError(
            "pyodbc is required for live FileMaker ODBC access.\n"
            "  pip install pyodbc\n"
            "You also need FileMaker Pro running with ODBC/JDBC sharing "
            "enabled (File > Sharing > Enable ODBC/JDBC Access) and the "
            "FileMaker ODBC driver installed."
        ) from exc

    connstr = _build_connstr(
        dsn=dsn, driver=driver, server=server,
        database=database, uid=uid, pwd=pwd,
    )
    return pyodbc.connect(connstr)


def read_odbc(query: str, **connect_kwargs: Any) -> pd.DataFrame:
    """
    Execute a SELECT against the live FileMaker database and return a DataFrame.

    All keyword args are forwarded to the connection helper:
        dsn, driver, server, database, uid, pwd

    Example:
        df = read_odbc(
            "SELECT case_id, diagnosis FROM cases",
            uid="admin", pwd="secret",
        )
    """
    with _connect(**connect_kwargs) as conn:
        return pd.read_sql(query, conn)


def list_tables_odbc(**connect_kwargs: Any) -> list[str]:
    """
    Return the names of tables (FileMaker layouts / TOs) visible via ODBC.
    Use this to discover what's queryable before writing SELECTs.
    """
    with _connect(**connect_kwargs) as conn:
        cursor = conn.cursor()
        return [row.table_name for row in cursor.tables(tableType="TABLE")]


def list_columns_odbc(table: str, **connect_kwargs: Any) -> list[tuple[str, str]]:
    """
    Return `(column_name, type_name)` tuples for a given table.
    """
    with _connect(**connect_kwargs) as conn:
        cursor = conn.cursor()
        return [(row.column_name, row.type_name) for row in cursor.columns(table=table)]


# --- Smoke test -------------------------------------------------------------

if __name__ == "__main__":
    # Quick check that the ODBC path is wired up. Requires FileMaker running
    # with sharing enabled and pyodbc installed.
    #
    # Usage:
    #     python filemaker_io.py                 # list tables
    #     python filemaker_io.py "SELECT ..."    # run a query and print head()
    import sys

    if len(sys.argv) == 1:
        print(f"Default DB: {DEFAULT_DB_PATH}")
        print("Listing tables via ODBC...")
        for name in list_tables_odbc():
            print(f"  {name}")
    else:
        sql = sys.argv[1]
        df = read_odbc(sql)
        print(df.head())
        print(f"\nshape: {df.shape}")
        print(f"columns: {list(df.columns)}")

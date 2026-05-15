"""
data_loader.py
--------------
Load and parse Bureau of Transportation Statistics (BTS) Border Crossing Entry Data.

Expected CSV columns (official BTS schema):
    Port Name, State, Port Code, Border, Date, Measure, Value

Usage:
    from src.data_loader import BorderCrossingLoader

    loader = BorderCrossingLoader("data/Border_Crossing_Entry_Data.csv")
    df = loader.load()
    trucks = loader.filter(measure="Trucks", border="US-Mexico Border")
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Official BTS column names
REQUIRED_COLUMNS = {"Port Name", "State", "Port Code", "Border", "Date", "Measure", "Value"}

VALID_MEASURES = [
    "Trucks",
    "Truck Containers Full",
    "Truck Containers Empty",
    "Buses",
    "Bus Passengers",
    "Personal Vehicles",
    "Personal Vehicle Passengers",
    "Pedestrians",
    "Train Passengers",
    "Trains",
]

VALID_BORDERS = ["US-Mexico Border", "US-Canada Border"]


class BorderCrossingLoader:
    """
    Loads, validates, and cleans BTS Border Crossing Entry Data.

    Parameters
    ----------
    filepath : str or Path
        Path to the BTS CSV file.
    """

    def __init__(self, filepath: str | Path = "data/Border_Crossing_Entry_Data.csv"):
        self.filepath = Path(filepath)
        self._df: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self, nrows: int | None = None) -> pd.DataFrame:
        """
        Load and return the cleaned dataset.

        Parameters
        ----------
        nrows : int, optional
            Limit rows for fast testing.

        Returns
        -------
        pd.DataFrame
            Cleaned dataframe with a parsed datetime column ``period``.
        """
        if not self.filepath.exists():
            raise FileNotFoundError(
                f"Dataset not found at '{self.filepath}'.\n"
                "Run `python generate_sample_data.py` to create sample data, or\n"
                "download the real dataset from:\n"
                "  https://data.transportation.gov/api/views/keg4-3bc2/rows.csv?accessType=DOWNLOAD"
            )

        logger.info("Loading data from %s ...", self.filepath)
        df = pd.read_csv(self.filepath, nrows=nrows, low_memory=False)

        self._validate_columns(df)
        df = self._clean(df)

        logger.info("Loaded %d rows, %d unique ports, date range %s to %s",
                    len(df),
                    df["Port Name"].nunique(),
                    df["period"].min().strftime("%Y-%m"),
                    df["period"].max().strftime("%Y-%m"))

        self._df = df
        return df

    def filter(
        self,
        measure: str | None = None,
        border: str | None = None,
        state: str | None = None,
        port: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """
        Return a filtered view of the loaded dataset.

        Parameters
        ----------
        measure : str, optional
            One of the VALID_MEASURES (e.g. "Trucks").
        border : str, optional
            "US-Mexico Border" or "US-Canada Border".
        state : str, optional
            US state name (e.g. "Texas").
        port : str, optional
            Port name (e.g. "San Ysidro").
        start_date : str, optional
            ISO date string "YYYY-MM" (inclusive).
        end_date : str, optional
            ISO date string "YYYY-MM" (inclusive).

        Returns
        -------
        pd.DataFrame
        """
        if self._df is None:
            raise RuntimeError("Call load() before filter().")

        df = self._df.copy()

        if measure:
            df = df[df["Measure"] == measure]
        if border:
            df = df[df["Border"] == border]
        if state:
            df = df[df["State"] == state]
        if port:
            df = df[df["Port Name"] == port]
        if start_date:
            df = df[df["period"] >= pd.to_datetime(start_date)]
        if end_date:
            df = df[df["period"] <= pd.to_datetime(end_date)]

        return df.reset_index(drop=True)

    def monthly_aggregate(
        self,
        measure: str | None = None,
        border: str | None = None,
        group_by: list[str] | None = None,
    ) -> pd.DataFrame:
        """
        Aggregate crossings to monthly totals.

        Parameters
        ----------
        measure : str, optional
            Filter to this measure before aggregating.
        border : str, optional
            Filter to this border before aggregating.
        group_by : list of str, optional
            Additional columns to include in group-by (e.g. ["Border", "Measure"]).
            Defaults to ["period"].

        Returns
        -------
        pd.DataFrame
            Columns: group_by columns + Value (summed).
        """
        df = self.filter(measure=measure, border=border)
        keys = group_by if group_by else ["period"]
        agg = df.groupby(keys, observed=True)["Value"].sum().reset_index()
        return agg.sort_values(keys)

    def summary(self) -> dict:
        """Return basic statistics about the loaded dataset."""
        if self._df is None:
            raise RuntimeError("Call load() before summary().")

        df = self._df
        return {
            "total_rows": len(df),
            "date_range": (df["period"].min(), df["period"].max()),
            "borders": df["Border"].unique().tolist(),
            "states": sorted(df["State"].unique().tolist()),
            "measures": sorted(df["Measure"].unique().tolist()),
            "total_ports": df["Port Name"].nunique(),
            "total_crossings": int(df["Value"].sum()),
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _validate_columns(self, df: pd.DataFrame) -> None:
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"CSV is missing required columns: {missing}\n"
                f"Found columns: {list(df.columns)}"
            )

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        # Strip whitespace from string columns
        for col in ["Port Name", "State", "Border", "Date", "Measure"]:
            df[col] = df[col].astype(str).str.strip()

        # Parse the BTS date format "MM YYYY" -> datetime
        df["period"] = pd.to_datetime(df["Date"], format="%m %Y", errors="coerce")

        # Drop rows where date parsing failed
        bad_dates = df["period"].isna().sum()
        if bad_dates > 0:
            logger.warning("Dropping %d rows with unparseable dates.", bad_dates)
            df = df.dropna(subset=["period"])

        # Coerce Value to numeric, fill NaN with 0
        df["Value"] = pd.to_numeric(df["Value"], errors="coerce").fillna(0).astype(int)

        # Drop negative values (data quality issue)
        neg = (df["Value"] < 0).sum()
        if neg > 0:
            logger.warning("Dropping %d rows with negative Value.", neg)
            df = df[df["Value"] >= 0]

        # Cast Port Code to string (sometimes has leading zeros in raw data)
        df["Port Code"] = df["Port Code"].astype(str).str.strip()

        # Add convenience columns
        df["year"] = df["period"].dt.year
        df["month"] = df["period"].dt.month
        df["quarter"] = df["period"].dt.quarter

        return df.reset_index(drop=True)


# ------------------------------------------------------------------
# Convenience function
# ------------------------------------------------------------------

def load_data(filepath: str = "data/Border_Crossing_Entry_Data.csv", **kwargs) -> pd.DataFrame:
    """One-liner to load the full dataset."""
    loader = BorderCrossingLoader(filepath)
    return loader.load(**kwargs)


if __name__ == "__main__":
    loader = BorderCrossingLoader()
    df = loader.load()
    summary = loader.summary()
    print("\n=== Dataset Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

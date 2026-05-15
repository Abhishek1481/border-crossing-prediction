"""
eda.py
------
Exploratory Data Analysis for the BTS Border Crossing dataset.

Analyses:
  - Overall volume trends by year
  - Border comparison: US-Mexico vs US-Canada
  - Top ports by crossing volume
  - Mode (measure) breakdown
  - COVID-19 impact analysis (2019-2023)
  - Seasonal patterns by month

Usage:
    from src.data_loader import BorderCrossingLoader
    from src.eda import BorderCrossingEDA

    loader = BorderCrossingLoader()
    df = loader.load()
    eda = BorderCrossingEDA(df)
    eda.run_all()
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BorderCrossingEDA:
    """
    Encapsulates all EDA computations for the BTS border crossing dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe from BorderCrossingLoader.load().
    output_dir : str or Path, optional
        Where to save CSV summaries. Default is "outputs/eda/".
    """

    def __init__(self, df: pd.DataFrame, output_dir: str | Path = "outputs/eda"):
        self.df = df
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public: run everything
    # ------------------------------------------------------------------

    def run_all(self) -> dict:
        """Run all EDA analyses and return results dict."""
        results = {}
        results["annual_trends"] = self.annual_trends()
        results["border_comparison"] = self.border_comparison()
        results["top_ports"] = self.top_ports(n=15)
        results["measure_breakdown"] = self.measure_breakdown()
        results["covid_impact"] = self.covid_impact()
        results["seasonal_patterns"] = self.seasonal_patterns()
        results["monthly_totals"] = self.monthly_totals()
        logger.info("EDA complete. Results saved to %s", self.output_dir)
        return results

    # ------------------------------------------------------------------
    # Analysis methods
    # ------------------------------------------------------------------

    def annual_trends(self) -> pd.DataFrame:
        """Total crossings by year and border."""
        agg = (
            self.df.groupby(["year", "Border", "Measure"], observed=True)["Value"]
            .sum()
            .reset_index()
        )
        agg.to_csv(self.output_dir / "annual_trends.csv", index=False)
        logger.info("annual_trends: %d rows", len(agg))
        return agg

    def border_comparison(self) -> pd.DataFrame:
        """Monthly totals split by US-Mexico vs US-Canada."""
        agg = (
            self.df.groupby(["period", "Border"], observed=True)["Value"]
            .sum()
            .reset_index()
            .sort_values("period")
        )
        agg.to_csv(self.output_dir / "border_comparison.csv", index=False)
        return agg

    def top_ports(self, n: int = 15) -> pd.DataFrame:
        """Top N ports by total crossing volume."""
        agg = (
            self.df.groupby(["Port Name", "State", "Border"], observed=True)["Value"]
            .sum()
            .reset_index()
            .sort_values("Value", ascending=False)
            .head(n)
        )
        agg["rank"] = range(1, len(agg) + 1)
        agg.to_csv(self.output_dir / "top_ports.csv", index=False)
        logger.info("top_ports (top %d):\n%s", n, agg[["rank", "Port Name", "State", "Value"]].to_string(index=False))
        return agg

    def measure_breakdown(self) -> pd.DataFrame:
        """Total volume by measure type and border."""
        agg = (
            self.df.groupby(["Measure", "Border"], observed=True)["Value"]
            .sum()
            .reset_index()
            .sort_values("Value", ascending=False)
        )
        pct = agg["Value"] / agg["Value"].sum() * 100
        agg["pct_of_total"] = pct.round(2)
        agg.to_csv(self.output_dir / "measure_breakdown.csv", index=False)
        return agg

    def covid_impact(self) -> pd.DataFrame:
        """
        Compare monthly volumes in 2019 vs 2020, 2021, 2022, 2023.
        Returns year-over-year change by measure and border.
        """
        covid_years = [2019, 2020, 2021, 2022, 2023]
        sub = self.df[self.df["year"].isin(covid_years)].copy()

        monthly = (
            sub.groupby(["year", "month", "Measure", "Border"], observed=True)["Value"]
            .sum()
            .reset_index()
        )

        # Pivot to compute YoY changes vs 2019 baseline
        pivot = monthly.pivot_table(
            index=["month", "Measure", "Border"],
            columns="year",
            values="Value",
            observed=True,
        ).reset_index()
        pivot.columns.name = None

        for yr in [2020, 2021, 2022, 2023]:
            if yr in pivot.columns and 2019 in pivot.columns:
                pivot[f"pct_change_{yr}_vs_2019"] = (
                    (pivot[yr] - pivot[2019]) / pivot[2019].replace(0, np.nan) * 100
                ).round(2)

        pivot.to_csv(self.output_dir / "covid_impact.csv", index=False)

        # Summary: worst month in 2020 per measure
        if 2020 in pivot.columns and 2019 in pivot.columns:
            worst = pivot.nsmallest(10, "pct_change_2020_vs_2019")[
                ["Measure", "Border", "month", 2019, 2020, "pct_change_2020_vs_2019"]
            ]
            logger.info("COVID impact - worst months in 2020 vs 2019:\n%s", worst.to_string(index=False))

        return pivot

    def seasonal_patterns(self) -> pd.DataFrame:
        """
        Average monthly crossings by measure to reveal seasonal cycles.
        Normalized to index (Jan = 100) to compare across measures.
        """
        # Exclude COVID years for clean seasonality signal
        pre_covid = self.df[
            (self.df["year"] >= 2010) & (self.df["year"] <= 2019)
        ].copy()

        monthly_avg = (
            pre_covid.groupby(["month", "Measure", "Border"], observed=True)["Value"]
            .mean()
            .reset_index()
        )

        # Compute seasonal index relative to annual mean
        overall_avg = monthly_avg.groupby(["Measure", "Border"], observed=True)["Value"].transform("mean")
        monthly_avg["seasonal_index"] = (monthly_avg["Value"] / overall_avg * 100).round(2)

        monthly_avg.to_csv(self.output_dir / "seasonal_patterns.csv", index=False)
        return monthly_avg

    def monthly_totals(self) -> pd.DataFrame:
        """All-mode monthly total crossings over the full date range."""
        agg = (
            self.df.groupby("period", observed=True)["Value"]
            .sum()
            .reset_index()
            .sort_values("period")
        )
        agg.to_csv(self.output_dir / "monthly_totals.csv", index=False)
        return agg

    def port_time_series(self, port_name: str, measure: str) -> pd.DataFrame:
        """
        Return a monthly time series for a specific port and measure.

        Parameters
        ----------
        port_name : str
        measure : str

        Returns
        -------
        pd.DataFrame with columns [period, Value]
        """
        sub = self.df[
            (self.df["Port Name"] == port_name) & (self.df["Measure"] == measure)
        ][["period", "Value"]].sort_values("period").reset_index(drop=True)
        return sub

    def print_summary(self) -> None:
        """Print a formatted EDA summary to stdout."""
        df = self.df
        print("\n" + "=" * 60)
        print("BORDER CROSSING DATA - EDA SUMMARY")
        print("=" * 60)
        print(f"  Total rows          : {len(df):,}")
        print(f"  Date range          : {df['period'].min():%Y-%m} to {df['period'].max():%Y-%m}")
        print(f"  Total crossings     : {df['Value'].sum():,.0f}")
        print(f"  Unique ports        : {df['Port Name'].nunique()}")
        print(f"  States              : {df['State'].nunique()}")
        print(f"  Measures            : {', '.join(sorted(df['Measure'].unique()))}")

        print("\n  --- Top 5 Ports by Volume ---")
        top5 = (
            df.groupby("Port Name", observed=True)["Value"]
            .sum()
            .sort_values(ascending=False)
            .head(5)
        )
        for port, val in top5.items():
            print(f"  {port:<30} {val:>15,.0f}")

        print("\n  --- Volume by Border ---")
        border_vol = df.groupby("Border", observed=True)["Value"].sum()
        for border, val in border_vol.items():
            print(f"  {border:<35} {val:>15,.0f}")

        print("\n  --- COVID Impact (Pedestrians, Mexico Border) ---")
        ped_mex = df[
            (df["Measure"] == "Pedestrians")
            & (df["Border"] == "US-Mexico Border")
            & (df["year"].isin([2019, 2020]))
        ]
        if not ped_mex.empty:
            by_year = ped_mex.groupby("year")["Value"].sum()
            if 2019 in by_year and 2020 in by_year:
                drop = (by_year[2020] - by_year[2019]) / by_year[2019] * 100
                print(f"  2019 total: {by_year[2019]:,.0f}")
                print(f"  2020 total: {by_year[2020]:,.0f}")
                print(f"  YoY change: {drop:.1f}%")

        print("=" * 60 + "\n")


if __name__ == "__main__":
    from src.data_loader import BorderCrossingLoader

    loader = BorderCrossingLoader()
    df = loader.load()
    eda = BorderCrossingEDA(df)
    eda.print_summary()
    eda.run_all()

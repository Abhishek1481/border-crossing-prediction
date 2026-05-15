"""
time_series.py
--------------
Time series decomposition and forecasting for border crossing data.

Methods:
  - STL (Seasonal-Trend decomposition using LOESS) via statsmodels
  - SARIMA univariate forecasting
  - Trend analysis and changepoint detection

Usage:
    from src.data_loader import BorderCrossingLoader
    from src.time_series import TimeSeriesAnalyzer

    loader = BorderCrossingLoader()
    df = loader.load()
    analyzer = TimeSeriesAnalyzer(df)
    decomp = analyzer.stl_decompose(measure="Pedestrians", border="US-Mexico Border")
    forecast = analyzer.sarima_forecast(measure="Trucks", periods=12)
"""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)


class TimeSeriesAnalyzer:
    """
    Time series decomposition and forecasting for BTS border crossing data.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe from BorderCrossingLoader.load().
    output_dir : str or Path
    """

    def __init__(self, df: pd.DataFrame, output_dir: str | Path = "outputs/timeseries"):
        self.df = df
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._decomp_cache: dict = {}

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------

    def _get_monthly_series(
        self,
        measure: str,
        border: str | None = None,
        port: str | None = None,
        start_date: str | None = None,
    ) -> pd.Series:
        """
        Extract a monthly time series for a given measure/border/port.

        Returns a pd.Series indexed by period (DatetimeIndex, monthly freq).
        """
        mask = self.df["Measure"] == measure
        if border:
            mask &= self.df["Border"] == border
        if port:
            mask &= self.df["Port Name"] == port

        sub = self.df[mask].copy()
        if sub.empty:
            raise ValueError(
                f"No data for measure='{measure}', border='{border}', port='{port}'"
            )

        agg = (
            sub.groupby("period", observed=True)["Value"]
            .sum()
            .reset_index()
            .sort_values("period")
        )

        ts = agg.set_index("period")["Value"]
        ts = ts.asfreq("MS").fillna(0)

        if start_date:
            ts = ts[ts.index >= pd.Timestamp(start_date)]

        return ts

    # ------------------------------------------------------------------
    # STL Decomposition
    # ------------------------------------------------------------------

    def stl_decompose(
        self,
        measure: str = "Pedestrians",
        border: str | None = "US-Mexico Border",
        port: str | None = None,
        seasonal: int = 13,
        start_date: str = "2010-01-01",
    ) -> dict:
        """
        Apply STL decomposition to a monthly time series.

        Parameters
        ----------
        measure : str
        border : str, optional
        port : str, optional
        seasonal : int
            Seasonal window for LOESS smoothing (must be odd; 13 = 13-month window).
        start_date : str
            Exclude data before this date for cleaner decomposition.

        Returns
        -------
        dict with keys:
            - series : original monthly series
            - trend : trend component
            - seasonal : seasonal component
            - residual : residual component
            - stl_result : raw statsmodels STL result object
            - stats : summary statistics
        """
        ts = self._get_monthly_series(measure, border, port, start_date=start_date)

        if len(ts) < 24:
            raise ValueError(
                f"Time series too short for STL ({len(ts)} months). Need at least 24."
            )

        logger.info(
            "Running STL decomposition: measure=%s, n=%d months, seasonal=%d",
            measure, len(ts), seasonal,
        )

        stl = STL(ts, seasonal=seasonal, robust=True)
        result = stl.fit()

        decomp = {
            "series": ts,
            "trend": result.trend,
            "seasonal": result.seasonal,
            "residual": result.resid,
            "stl_result": result,
            "stats": self._decomp_stats(ts, result),
        }

        # Cache for reuse in visualizations
        cache_key = f"{measure}|{border}|{port}"
        self._decomp_cache[cache_key] = decomp

        # Save components to CSV
        components_df = pd.DataFrame({
            "period": ts.index,
            "observed": ts.values,
            "trend": result.trend,
            "seasonal": result.seasonal,
            "residual": result.resid,
        })
        safe_name = measure.replace(" ", "_").lower()
        components_df.to_csv(
            self.output_dir / f"stl_{safe_name}.csv", index=False
        )

        self._log_decomp_summary(decomp["stats"], measure)
        return decomp

    def stl_decompose_multiple(
        self,
        measures: list[str] | None = None,
        border: str = "US-Mexico Border",
    ) -> dict[str, dict]:
        """
        Run STL decomposition for multiple measures.

        Returns
        -------
        dict mapping measure name -> decomp dict
        """
        if measures is None:
            measures = ["Trucks", "Buses", "Pedestrians", "Personal Vehicles"]

        results = {}
        for measure in measures:
            try:
                results[measure] = self.stl_decompose(measure=measure, border=border)
            except Exception as e:
                logger.warning("STL failed for %s: %s", measure, e)
        return results

    # ------------------------------------------------------------------
    # SARIMA Forecasting
    # ------------------------------------------------------------------

    def sarima_forecast(
        self,
        measure: str = "Trucks",
        border: str | None = "US-Mexico Border",
        port: str | None = None,
        periods: int = 12,
        order: tuple = (1, 1, 1),
        seasonal_order: tuple = (1, 1, 1, 12),
        start_date: str = "2015-01-01",
    ) -> dict:
        """
        Fit a SARIMA model and generate out-of-sample forecasts.

        Parameters
        ----------
        measure : str
        border : str, optional
        port : str, optional
        periods : int
            Number of months to forecast ahead.
        order : tuple
            ARIMA (p, d, q) order.
        seasonal_order : tuple
            Seasonal (P, D, Q, m) order. Default m=12 for monthly data.
        start_date : str

        Returns
        -------
        dict with keys:
            - forecast : pd.Series of point forecasts
            - conf_int : pd.DataFrame with lower/upper 95% CI
            - fitted : in-sample fitted values
            - model_result : raw statsmodels result
            - aic, bic : information criteria
        """
        ts = self._get_monthly_series(measure, border, port, start_date=start_date)

        logger.info(
            "Fitting SARIMA%s x %s for %s, n=%d ...",
            order, seasonal_order, measure, len(ts),
        )

        model = SARIMAX(
            ts,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = model.fit(disp=False, maxiter=200)

        forecast_result = result.get_forecast(steps=periods)
        forecast = forecast_result.predicted_mean
        conf_int = forecast_result.conf_int(alpha=0.05)

        output = {
            "forecast": forecast,
            "conf_int": conf_int,
            "fitted": result.fittedvalues,
            "model_result": result,
            "aic": result.aic,
            "bic": result.bic,
            "series": ts,
        }

        # Save forecast to CSV
        forecast_df = pd.DataFrame({
            "period": forecast.index,
            "forecast": forecast.values,
            "lower_95": conf_int.iloc[:, 0].values,
            "upper_95": conf_int.iloc[:, 1].values,
        })
        safe_name = measure.replace(" ", "_").lower()
        forecast_df.to_csv(self.output_dir / f"sarima_forecast_{safe_name}.csv", index=False)

        logger.info(
            "SARIMA fit complete: AIC=%.1f, BIC=%.1f", result.aic, result.bic
        )
        return output

    # ------------------------------------------------------------------
    # Stationarity tests
    # ------------------------------------------------------------------

    def stationarity_tests(
        self, measure: str, border: str | None = None
    ) -> dict:
        """
        Run ADF and KPSS tests for stationarity.

        Returns
        -------
        dict with ADF and KPSS results.
        """
        ts = self._get_monthly_series(measure, border)

        # ADF test (H0: unit root present = non-stationary)
        adf_stat, adf_pval, _, _, adf_crit, _ = adfuller(ts, autolag="AIC")

        # KPSS test (H0: stationary)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_stat, kpss_pval, _, kpss_crit = kpss(ts, regression="c")

        result = {
            "measure": measure,
            "n_obs": len(ts),
            "adf_statistic": adf_stat,
            "adf_pvalue": adf_pval,
            "adf_stationary": adf_pval < 0.05,
            "adf_critical_5pct": adf_crit["5%"],
            "kpss_statistic": kpss_stat,
            "kpss_pvalue": kpss_pval,
            "kpss_stationary": kpss_pval > 0.05,
        }

        print(f"\n--- Stationarity Tests: {measure} ---")
        print(f"  ADF  statistic={adf_stat:.4f}, p={adf_pval:.4f}  -> "
              f"{'STATIONARY' if result['adf_stationary'] else 'NON-STATIONARY'}")
        print(f"  KPSS statistic={kpss_stat:.4f}, p={kpss_pval:.4f}  -> "
              f"{'STATIONARY' if result['kpss_stationary'] else 'NON-STATIONARY'}")
        return result

    # ------------------------------------------------------------------
    # Trend analysis
    # ------------------------------------------------------------------

    def trend_analysis(
        self,
        measure: str,
        border: str | None = None,
    ) -> dict:
        """
        Compute year-over-year growth rates and identify COVID-era disruption.

        Returns
        -------
        dict with annual totals, YoY changes, and COVID impact metrics.
        """
        ts = self._get_monthly_series(measure, border)
        annual = ts.resample("YE").sum()
        annual.index = annual.index.year

        yoy = annual.pct_change() * 100

        covid_impact = {}
        if 2019 in annual.index and 2020 in annual.index:
            covid_impact["drop_pct"] = float((annual[2020] - annual[2019]) / annual[2019] * 100)
            covid_impact["2019_total"] = int(annual[2019])
            covid_impact["2020_total"] = int(annual[2020])

        if 2019 in annual.index and 2022 in annual.index:
            covid_impact["recovery_pct_2022"] = float(
                (annual[2022] - annual[2019]) / annual[2019] * 100
            )

        return {
            "measure": measure,
            "annual_totals": annual.to_dict(),
            "yoy_changes": yoy.to_dict(),
            "covid_impact": covid_impact,
        }

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _decomp_stats(self, ts: pd.Series, result) -> dict:
        """Compute seasonal strength and trend strength from STL components."""
        var_resid = np.var(result.resid)
        var_seasonal_plus_resid = np.var(result.seasonal + result.resid)
        var_trend_plus_resid = np.var(result.trend + result.resid)

        # Seasonal and trend strength (per Cleveland et al. 1990)
        seasonal_strength = max(0, 1 - var_resid / (var_seasonal_plus_resid + 1e-9))
        trend_strength = max(0, 1 - var_resid / (var_trend_plus_resid + 1e-9))

        peak_month = pd.Series(result.seasonal, index=ts.index).groupby(
            ts.index.month
        ).mean().idxmax()
        trough_month = pd.Series(result.seasonal, index=ts.index).groupby(
            ts.index.month
        ).mean().idxmin()

        return {
            "n_obs": len(ts),
            "seasonal_strength": round(seasonal_strength, 4),
            "trend_strength": round(trend_strength, 4),
            "peak_month": int(peak_month),
            "trough_month": int(trough_month),
            "mean": float(ts.mean()),
            "std": float(ts.std()),
        }

    def _log_decomp_summary(self, stats: dict, measure: str) -> None:
        month_names = {
            1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
            7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
        }
        logger.info(
            "STL Summary [%s]: seasonal_strength=%.3f, trend_strength=%.3f, "
            "peak=%s, trough=%s",
            measure,
            stats["seasonal_strength"],
            stats["trend_strength"],
            month_names.get(stats["peak_month"], "?"),
            month_names.get(stats["trough_month"], "?"),
        )


if __name__ == "__main__":
    from src.data_loader import BorderCrossingLoader

    loader = BorderCrossingLoader()
    df = loader.load()

    analyzer = TimeSeriesAnalyzer(df)

    # STL decomposition for pedestrians
    decomp = analyzer.stl_decompose(
        measure="Pedestrians",
        border="US-Mexico Border",
        start_date="2010-01-01",
    )
    print(f"\nSTL Decomposition Stats: {decomp['stats']}")

    # Trend analysis for trucks
    trend = analyzer.trend_analysis("Trucks", border="US-Mexico Border")
    print(f"\nTruck COVID impact: {trend['covid_impact']}")

    # Stationarity
    analyzer.stationarity_tests("Trucks", border="US-Mexico Border")

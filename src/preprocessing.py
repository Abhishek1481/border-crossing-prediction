"""
preprocessing.py
----------------
Feature engineering pipeline for the BTS Border Crossing dataset.

Features generated:
  - Lag features (1, 3, 6, 12 months)
  - Rolling statistics (mean and std over 3, 6, 12 months)
  - Month-of-year and quarter dummy variables (seasonal encoding)
  - Year-over-year growth rate
  - COVID-era dummy variable (March 2020 - December 2021)
  - Port-level and measure-level encodings
  - Log-transformed target (optional)

Usage:
    from src.data_loader import BorderCrossingLoader
    from src.preprocessing import FeatureEngineer

    loader = BorderCrossingLoader()
    df = loader.load()
    fe = FeatureEngineer()
    ts = fe.build_port_series(df, port="Laredo", measure="Trucks")
    X_train, X_test, y_train, y_test = fe.train_test_split(ts)
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# Months when COVID restrictions were most severe
COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2021-12-01")

LAG_MONTHS = [1, 3, 6, 12]
ROLLING_WINDOWS = [3, 6, 12]


class FeatureEngineer:
    """
    Builds ML-ready feature matrices from the cleaned BTS dataset.

    Parameters
    ----------
    log_transform : bool
        Apply log1p to the target Value before computing features.
        Helps with skewed traffic distributions.
    """

    def __init__(self, log_transform: bool = True):
        self.log_transform = log_transform
        self._feature_names: list[str] = []

    @property
    def feature_names(self) -> list[str]:
        return self._feature_names

    # ------------------------------------------------------------------
    # Main pipeline entry points
    # ------------------------------------------------------------------

    def build_port_series(
        self, df: pd.DataFrame, port: str, measure: str, border: str | None = None
    ) -> pd.DataFrame:
        """
        Build a complete feature matrix for a single port + measure combination.

        Parameters
        ----------
        df : pd.DataFrame
            Raw dataframe from BorderCrossingLoader.load().
        port : str
            Port name (e.g. "Laredo").
        measure : str
            Measure (e.g. "Trucks").
        border : str, optional
            Filter to a specific border. If None, uses whichever border the port is on.

        Returns
        -------
        pd.DataFrame
            Feature matrix with target column ``y``.
        """
        mask = (df["Port Name"] == port) & (df["Measure"] == measure)
        if border:
            mask &= df["Border"] == border

        sub = df[mask][["period", "Value"]].sort_values("period").copy()

        if sub.empty:
            raise ValueError(f"No data found for port='{port}', measure='{measure}'.")

        # Ensure monthly frequency with no gaps
        sub = sub.set_index("period").asfreq("MS").fillna(0).reset_index()

        sub = self._add_target(sub)
        sub = self._add_temporal_features(sub)
        sub = self._add_lag_features(sub)
        sub = self._add_rolling_features(sub)
        sub = self._add_covid_dummy(sub)
        sub = sub.dropna().reset_index(drop=True)

        self._feature_names = [
            c for c in sub.columns if c not in ("period", "Value", "y")
        ]
        return sub

    def build_aggregate_series(
        self,
        df: pd.DataFrame,
        measure: str,
        border: str | None = None,
    ) -> pd.DataFrame:
        """
        Build a feature matrix for the aggregate (all-port sum) of a measure.

        Parameters
        ----------
        df : pd.DataFrame
        measure : str
        border : str, optional

        Returns
        -------
        pd.DataFrame
        """
        mask = df["Measure"] == measure
        if border:
            mask &= df["Border"] == border

        agg = (
            df[mask]
            .groupby("period", observed=True)["Value"]
            .sum()
            .reset_index()
            .sort_values("period")
        )
        agg = agg.set_index("period").asfreq("MS").fillna(0).reset_index()

        agg = self._add_target(agg)
        agg = self._add_temporal_features(agg)
        agg = self._add_lag_features(agg)
        agg = self._add_rolling_features(agg)
        agg = self._add_covid_dummy(agg)
        agg = agg.dropna().reset_index(drop=True)

        self._feature_names = [
            c for c in agg.columns if c not in ("period", "Value", "y")
        ]
        return agg

    def build_multi_port_matrix(
        self,
        df: pd.DataFrame,
        measure: str,
        top_n_ports: int = 10,
        border: str | None = None,
    ) -> pd.DataFrame:
        """
        Build a stacked feature matrix across the top N ports for a given measure.
        Includes port-level encoded features.

        Parameters
        ----------
        df : pd.DataFrame
        measure : str
        top_n_ports : int
        border : str, optional

        Returns
        -------
        pd.DataFrame
        """
        mask = df["Measure"] == measure
        if border:
            mask &= df["Border"] == border

        sub = df[mask].copy()

        # Select top ports by total volume
        top_ports = (
            sub.groupby("Port Name", observed=True)["Value"]
            .sum()
            .sort_values(ascending=False)
            .head(top_n_ports)
            .index.tolist()
        )
        sub = sub[sub["Port Name"].isin(top_ports)]

        frames = []
        for port in top_ports:
            port_df = (
                sub[sub["Port Name"] == port][["period", "Value"]]
                .sort_values("period")
                .set_index("period")
                .asfreq("MS")
                .fillna(0)
                .reset_index()
            )
            port_df = self._add_target(port_df)
            port_df = self._add_temporal_features(port_df)
            port_df = self._add_lag_features(port_df)
            port_df = self._add_rolling_features(port_df)
            port_df = self._add_covid_dummy(port_df)
            port_df["port"] = port
            frames.append(port_df)

        combined = pd.concat(frames, ignore_index=True)

        # Encode port as integer
        le = LabelEncoder()
        combined["port_encoded"] = le.fit_transform(combined["port"])
        combined = combined.dropna().reset_index(drop=True)

        self._feature_names = [
            c for c in combined.columns if c not in ("period", "Value", "y", "port")
        ]
        return combined

    def train_test_split(
        self,
        feature_df: pd.DataFrame,
        test_months: int = 24,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Chronological train/test split (no shuffling to prevent data leakage).

        Parameters
        ----------
        feature_df : pd.DataFrame
            Output from build_port_series() or build_aggregate_series().
        test_months : int
            Number of most recent months to hold out as test set.

        Returns
        -------
        X_train, X_test, y_train, y_test
        """
        feature_df = feature_df.sort_values("period").reset_index(drop=True)
        split_idx = len(feature_df) - test_months

        X = feature_df[self._feature_names]
        y = feature_df["y"]

        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        logger.info(
            "Train/test split: %d train rows, %d test rows (last %d months as test)",
            len(X_train), len(X_test), test_months,
        )
        return X_train, X_test, y_train, y_test

    # ------------------------------------------------------------------
    # Feature construction helpers
    # ------------------------------------------------------------------

    def _add_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add the model target column ``y``."""
        if self.log_transform:
            df["y"] = np.log1p(df["Value"])
        else:
            df["y"] = df["Value"].astype(float)
        return df

    def _add_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Month, quarter, and year features."""
        df["month"] = df["period"].dt.month
        df["year"] = df["period"].dt.year
        df["quarter"] = df["period"].dt.quarter

        # Cyclic encoding of month (preserves circular nature Jan-Dec)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

        # Month dummies
        for m in range(1, 13):
            df[f"month_{m}"] = (df["month"] == m).astype(int)

        # Quarter dummies
        for q in range(1, 5):
            df[f"q{q}"] = (df["quarter"] == q).astype(int)

        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Lag features for the target variable."""
        for lag in LAG_MONTHS:
            df[f"lag_{lag}m"] = df["y"].shift(lag)
        return df

    def _add_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Rolling mean and standard deviation."""
        for window in ROLLING_WINDOWS:
            df[f"roll_mean_{window}m"] = df["y"].shift(1).rolling(window).mean()
            df[f"roll_std_{window}m"] = df["y"].shift(1).rolling(window).std()

        # Year-over-year growth rate (using 12-month lag)
        df["yoy_growth"] = (df["y"] - df["y"].shift(12)) / (df["y"].shift(12).abs() + 1e-9)

        return df

    def _add_covid_dummy(self, df: pd.DataFrame) -> pd.DataFrame:
        """Binary COVID dummy: 1 for March 2020 - December 2021."""
        df["covid"] = (
            (df["period"] >= COVID_START) & (df["period"] <= COVID_END)
        ).astype(int)

        # COVID severity index: ramp up and ramp down
        df["covid_month_idx"] = 0
        covid_mask = df["covid"] == 1
        df.loc[covid_mask, "covid_month_idx"] = (
            (df.loc[covid_mask, "period"] - COVID_START).dt.days // 30 + 1
        )

        return df

    def inverse_transform_target(self, y_pred: np.ndarray) -> np.ndarray:
        """
        Reverse the log1p transform on model predictions.

        Parameters
        ----------
        y_pred : np.ndarray
            Predicted values in log1p space.

        Returns
        -------
        np.ndarray in original scale.
        """
        if self.log_transform:
            return np.expm1(y_pred)
        return y_pred


def describe_features(feature_df: pd.DataFrame) -> None:
    """Print a quick feature summary."""
    skip = {"period", "Value", "y", "port"}
    features = [c for c in feature_df.columns if c not in skip]
    print(f"\nFeature matrix: {len(feature_df)} rows x {len(features)} features")
    print(f"Date range: {feature_df['period'].min():%Y-%m} to {feature_df['period'].max():%Y-%m}")
    print(f"\nFeature list ({len(features)}):")
    for i, f in enumerate(features, 1):
        desc = feature_df[f].describe()
        print(f"  {i:>2}. {f:<25}  mean={desc['mean']:>10.3f}  std={desc['std']:>10.3f}")


if __name__ == "__main__":
    from src.data_loader import BorderCrossingLoader

    loader = BorderCrossingLoader()
    df = loader.load()

    fe = FeatureEngineer(log_transform=True)
    feature_df = fe.build_aggregate_series(df, measure="Trucks", border="US-Mexico Border")
    describe_features(feature_df)

    X_train, X_test, y_train, y_test = fe.train_test_split(feature_df)
    print(f"\nX_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")

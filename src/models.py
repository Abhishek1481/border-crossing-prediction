"""
models.py
---------
Random Forest and Lasso regression models for border crossing forecasting.

Models:
  - RandomForestForecaster   : ensemble model with lag/seasonal features
  - LassoForecaster          : regularized linear model
  - NaiveBaseline            : persistence (last observed value)
  - ModelComparison          : trains all models, computes metrics, compares

Metrics: MAE, RMSE, R², MAPE

Usage:
    from src.data_loader import BorderCrossingLoader
    from src.preprocessing import FeatureEngineer
    from src.models import ModelComparison

    loader = BorderCrossingLoader()
    df = loader.load()
    fe = FeatureEngineer()
    feature_df = fe.build_aggregate_series(df, measure="Trucks", border="US-Mexico Border")
    X_train, X_test, y_train, y_test = fe.train_test_split(feature_df)

    comp = ModelComparison(fe)
    results = comp.fit_and_evaluate(X_train, X_test, y_train, y_test)
    comp.print_results()
"""

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LassoCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------
# Metric helpers
# ------------------------------------------------------------------

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> dict:
    """
    Compute MAE, RMSE, R², and MAPE.

    Parameters
    ----------
    y_true, y_pred : array-like
    label : str
        Model name for display.

    Returns
    -------
    dict with keys: model, mae, rmse, r2, mape
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    # MAPE - guard against zero actuals
    nonzero = y_true != 0
    mape = (
        np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
        if nonzero.any() else np.nan
    )

    return {"model": label, "mae": mae, "rmse": rmse, "r2": r2, "mape": mape}


# ------------------------------------------------------------------
# Individual model wrappers
# ------------------------------------------------------------------

class NaiveBaseline:
    """
    Naive persistence baseline: predict the value from ``lag_12m`` feature
    (same month last year), falling back to ``lag_1m`` if unavailable.
    """

    def __init__(self):
        self.lag_col: str = "lag_12m"
        self._fallback: str = "lag_1m"

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.lag_col in X.columns:
            return X[self.lag_col].values
        elif self._fallback in X.columns:
            logger.warning("lag_12m not found; using lag_1m as baseline.")
            return X[self._fallback].values
        else:
            raise ValueError("No lag column found for NaiveBaseline.")


class RandomForestForecaster:
    """
    Random Forest regressor with optional hyperparameter tuning.

    Parameters
    ----------
    n_estimators : int
    max_depth : int or None
    min_samples_leaf : int
    random_state : int
    """

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int | None = None,
        min_samples_leaf: int = 2,
        random_state: int = 42,
    ):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
        )
        self.feature_importances_: pd.Series | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestForecaster":
        logger.info("Fitting RandomForest on %d samples, %d features ...", len(X), X.shape[1])
        self.model.fit(X, y)
        self.feature_importances_ = pd.Series(
            self.model.feature_importances_, index=X.columns
        ).sort_values(ascending=False)
        logger.info("RandomForest fit complete.")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def cross_validate(
        self, X: pd.DataFrame, y: pd.Series, n_splits: int = 5
    ) -> dict:
        """TimeSeriesSplit cross-validation."""
        tscv = TimeSeriesSplit(n_splits=n_splits)
        neg_mae = cross_val_score(
            self.model, X, y, cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1
        )
        neg_r2 = cross_val_score(self.model, X, y, cv=tscv, scoring="r2", n_jobs=-1)
        return {
            "cv_mae_mean": -neg_mae.mean(),
            "cv_mae_std": neg_mae.std(),
            "cv_r2_mean": neg_r2.mean(),
            "cv_r2_std": neg_r2.std(),
        }

    def save(self, path: str | Path) -> None:
        joblib.dump(self.model, path)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "RandomForestForecaster":
        obj = cls()
        obj.model = joblib.load(path)
        return obj


class LassoForecaster:
    """
    Lasso regression with automatic alpha selection via LassoCV.

    Parameters
    ----------
    alphas : array-like, optional
        Alpha values to evaluate in cross-validation.
    max_iter : int
    cv : int
        Number of folds for LassoCV.
    """

    def __init__(
        self,
        alphas: np.ndarray | None = None,
        max_iter: int = 10_000,
        cv: int = 5,
    ):
        self.alphas = alphas if alphas is not None else np.logspace(-4, 2, 50)
        self.max_iter = max_iter
        self.cv = cv
        self.pipeline: Pipeline | None = None
        self.best_alpha_: float | None = None
        self.coef_: pd.Series | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LassoForecaster":
        logger.info("Fitting LassoCV on %d samples ...", len(X))
        tscv = TimeSeriesSplit(n_splits=self.cv)
        lasso_cv = LassoCV(
            alphas=self.alphas,
            cv=tscv,
            max_iter=self.max_iter,
            n_jobs=-1,
        )
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("lasso", lasso_cv),
        ])
        self.pipeline.fit(X, y)
        self.best_alpha_ = self.pipeline.named_steps["lasso"].alpha_

        raw_coef = self.pipeline.named_steps["lasso"].coef_
        self.coef_ = pd.Series(raw_coef, index=X.columns).sort_values(key=abs, ascending=False)

        n_nonzero = (raw_coef != 0).sum()
        logger.info(
            "LassoCV fit complete. Best alpha=%.4f, non-zero coefs=%d/%d",
            self.best_alpha_, n_nonzero, len(raw_coef),
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(X)

    def cross_validate(
        self, X: pd.DataFrame, y: pd.Series, n_splits: int = 5
    ) -> dict:
        tscv = TimeSeriesSplit(n_splits=n_splits)
        lasso = Lasso(alpha=self.best_alpha_ or 0.01, max_iter=self.max_iter)
        pipe = Pipeline([("scaler", StandardScaler()), ("lasso", lasso)])
        neg_mae = cross_val_score(pipe, X, y, cv=tscv, scoring="neg_mean_absolute_error")
        neg_r2 = cross_val_score(pipe, X, y, cv=tscv, scoring="r2")
        return {
            "cv_mae_mean": -neg_mae.mean(),
            "cv_mae_std": neg_mae.std(),
            "cv_r2_mean": neg_r2.mean(),
            "cv_r2_std": neg_r2.std(),
        }

    def save(self, path: str | Path) -> None:
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path: str | Path) -> "LassoForecaster":
        obj = cls()
        obj.pipeline = joblib.load(path)
        return obj


# ------------------------------------------------------------------
# Comparison runner
# ------------------------------------------------------------------

class ModelComparison:
    """
    Trains Naive Baseline, Random Forest, and Lasso on the same split
    and compares metrics.

    Parameters
    ----------
    feature_engineer : FeatureEngineer
        Used for inverse_transform_target on log-transformed predictions.
    output_dir : str or Path
        Where to save model artifacts and metric CSVs.
    """

    def __init__(self, feature_engineer=None, output_dir: str | Path = "outputs/models"):
        self.fe = feature_engineer
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.rf = RandomForestForecaster()
        self.lasso = LassoForecaster()
        self.baseline = NaiveBaseline()

        self._results: list[dict] = []
        self._cv_results: dict[str, dict] = {}
        self._predictions: dict[str, np.ndarray] = {}

    def fit_and_evaluate(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
        run_cv: bool = True,
    ) -> list[dict]:
        """
        Fit all models and compute test-set metrics.

        Returns
        -------
        list of dicts with keys: model, mae, rmse, r2, mape
        """
        # --- Naive Baseline ---
        baseline_pred = self.baseline.predict(X_test)
        baseline_metrics = compute_metrics(y_test.values, baseline_pred, "Naive Baseline")
        self._results.append(baseline_metrics)
        self._predictions["Naive Baseline"] = baseline_pred

        # --- Random Forest ---
        self.rf.fit(X_train, y_train)
        rf_pred = self.rf.predict(X_test)
        rf_metrics = compute_metrics(y_test.values, rf_pred, "Random Forest")
        self._results.append(rf_metrics)
        self._predictions["Random Forest"] = rf_pred

        if run_cv:
            self._cv_results["Random Forest"] = self.rf.cross_validate(X_train, y_train)

        # --- Lasso ---
        self.lasso.fit(X_train, y_train)
        lasso_pred = self.lasso.predict(X_test)
        lasso_metrics = compute_metrics(y_test.values, lasso_pred, "Lasso")
        self._results.append(lasso_metrics)
        self._predictions["Lasso"] = lasso_pred

        if run_cv:
            self._cv_results["Lasso"] = self.lasso.cross_validate(X_train, y_train)

        # Save artifacts
        self.rf.save(self.output_dir / "random_forest.joblib")
        self.lasso.save(self.output_dir / "lasso.joblib")
        self._save_metrics()

        return self._results

    def get_predictions(self) -> dict[str, np.ndarray]:
        """Return predictions dict (model name -> array)."""
        return self._predictions

    def get_feature_importance(self) -> pd.DataFrame:
        """Return Random Forest feature importances."""
        if self.rf.feature_importances_ is None:
            raise RuntimeError("Fit models first.")
        return self.rf.feature_importances_.reset_index().rename(
            columns={"index": "feature", 0: "importance"}
        )

    def get_lasso_coefficients(self) -> pd.DataFrame:
        """Return Lasso coefficients (non-zero only)."""
        if self.lasso.coef_ is None:
            raise RuntimeError("Fit models first.")
        coef = self.lasso.coef_
        nonzero = coef[coef != 0]
        return nonzero.reset_index().rename(columns={"index": "feature", 0: "coefficient"})

    def print_results(self) -> None:
        """Print a formatted metrics comparison table."""
        if not self._results:
            raise RuntimeError("Run fit_and_evaluate() first.")

        print("\n" + "=" * 70)
        print("MODEL COMPARISON - Test Set Metrics")
        print("=" * 70)
        print(f"{'Model':<20} {'MAE':>10} {'RMSE':>10} {'R2':>8} {'MAPE':>8}")
        print("-" * 70)
        for r in self._results:
            print(
                f"{r['model']:<20} {r['mae']:>10.4f} {r['rmse']:>10.4f} "
                f"{r['r2']:>8.4f} {r['mape']:>7.1f}%"
            )

        if self._cv_results:
            print("\n--- Cross-Validation (TimeSeriesSplit, 5 folds) ---")
            for name, cv in self._cv_results.items():
                print(
                    f"  {name:<20}  CV-MAE={cv['cv_mae_mean']:.4f} ± {cv['cv_mae_std']:.4f}"
                    f"  CV-R2={cv['cv_r2_mean']:.4f} ± {cv['cv_r2_std']:.4f}"
                )

        print("\n--- Random Forest Feature Importance (top 15) ---")
        if self.rf.feature_importances_ is not None:
            top15 = self.rf.feature_importances_.head(15)
            for feat, imp in top15.items():
                bar = "#" * int(imp * 50)
                print(f"  {feat:<30} {imp:.4f}  {bar}")

        if self.lasso.best_alpha_:
            print(f"\n  Lasso best alpha: {self.lasso.best_alpha_:.4f}")

        print("=" * 70 + "\n")

    def _save_metrics(self) -> None:
        metrics_df = pd.DataFrame(self._results)
        metrics_df.to_csv(self.output_dir / "metrics.csv", index=False)
        logger.info("Metrics saved to %s", self.output_dir / "metrics.csv")


if __name__ == "__main__":
    from src.data_loader import BorderCrossingLoader
    from src.preprocessing import FeatureEngineer

    loader = BorderCrossingLoader()
    df = loader.load()

    fe = FeatureEngineer(log_transform=True)
    feature_df = fe.build_aggregate_series(df, measure="Trucks", border="US-Mexico Border")
    X_train, X_test, y_train, y_test = fe.train_test_split(feature_df)

    comp = ModelComparison(fe)
    comp.fit_and_evaluate(X_train, X_test, y_train, y_test)
    comp.print_results()

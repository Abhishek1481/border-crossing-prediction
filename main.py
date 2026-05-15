"""
main.py
-------
CLI entrypoint for the Border Crossing Prediction project.

Orchestrates the full pipeline:
  1. Data loading
  2. Exploratory data analysis
  3. Feature engineering
  4. Model training and evaluation (Random Forest, Lasso)
  5. Time series decomposition and forecasting (STL, SARIMA)
  6. Visualization generation

Usage:
    python main.py --all
    python main.py --eda
    python main.py --models --measure Trucks --border "US-Mexico Border"
    python main.py --timeseries --measure Pedestrians
    python main.py --all --data data/my_data.csv --output outputs/
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


# ------------------------------------------------------------------
# Step runners
# ------------------------------------------------------------------

def run_eda(df: pd.DataFrame, output_dir: Path) -> dict:
    """Run EDA and save results."""
    from src.eda import BorderCrossingEDA

    logger.info("=" * 50)
    logger.info("STEP 1: Exploratory Data Analysis")
    logger.info("=" * 50)

    eda = BorderCrossingEDA(df, output_dir=output_dir / "eda")
    eda.print_summary()
    results = eda.run_all()
    logger.info("EDA complete.")
    return results


def run_visualizations(df: pd.DataFrame, eda_results: dict, output_dir: Path) -> None:
    """Generate all Plotly charts."""
    from src.visualizations import Visualizer

    logger.info("=" * 50)
    logger.info("STEP 2: Generating Visualizations")
    logger.info("=" * 50)

    viz = Visualizer(output_dir=output_dir / "figures")

    # 1. Volume trends
    if "border_comparison" in eda_results:
        viz.plot_volume_trends(eda_results["border_comparison"])

    # 2. COVID impact
    if "covid_impact" in eda_results:
        viz.plot_covid_impact(eda_results["covid_impact"])

    # 3. Seasonal heatmaps
    for measure in ["Pedestrians", "Trucks", "Personal Vehicles"]:
        try:
            viz.plot_seasonal_heatmap(df, measure=measure, border="US-Mexico Border")
        except Exception as e:
            logger.warning("Heatmap failed for %s: %s", measure, e)

    # 4. Top ports
    if "top_ports" in eda_results:
        viz.plot_top_ports(eda_results["top_ports"])

    # 5. Mode breakdown
    if "measure_breakdown" in eda_results:
        for border in ["US-Mexico Border", "US-Canada Border"]:
            try:
                viz.plot_mode_breakdown(eda_results["measure_breakdown"], border=border)
            except Exception as e:
                logger.warning("Mode breakdown failed for %s: %s", border, e)

    # 6. Recovery trajectory
    try:
        viz.plot_recovery_trajectory(df, border="US-Mexico Border")
    except Exception as e:
        logger.warning("Recovery trajectory failed: %s", e)

    logger.info("Visualizations complete.")


def run_preprocessing(
    df: pd.DataFrame,
    measure: str = "Trucks",
    border: str = "US-Mexico Border",
) -> tuple:
    """Run feature engineering and return train/test splits."""
    from src.preprocessing import FeatureEngineer, describe_features

    logger.info("=" * 50)
    logger.info("STEP 3: Feature Engineering")
    logger.info("=" * 50)
    logger.info("Measure: %s | Border: %s", measure, border)

    fe = FeatureEngineer(log_transform=True)
    feature_df = fe.build_aggregate_series(df, measure=measure, border=border)
    describe_features(feature_df)

    X_train, X_test, y_train, y_test = fe.train_test_split(feature_df, test_months=24)
    return fe, feature_df, X_train, X_test, y_train, y_test


def run_models(
    fe,
    feature_df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
    viz=None,
) -> dict:
    """Train and evaluate models."""
    from src.models import ModelComparison

    logger.info("=" * 50)
    logger.info("STEP 4: Model Training & Evaluation")
    logger.info("=" * 50)

    comp = ModelComparison(fe, output_dir=output_dir / "models")
    results = comp.fit_and_evaluate(X_train, X_test, y_train, y_test, run_cv=True)
    comp.print_results()

    # Visualize predictions vs actuals
    if viz is not None:
        test_periods = feature_df.sort_values("period").tail(len(X_test))["period"]
        predictions = comp.get_predictions()
        viz.plot_predictions_vs_actuals(
            test_periods=pd.DatetimeIndex(test_periods),
            y_test=y_test.values,
            predictions=predictions,
            log_transformed=True,
        )

        # Feature importance
        fi = comp.rf.feature_importances_
        if fi is not None:
            viz.plot_feature_importance(fi)

    return {"metrics": results, "comparison": comp}


def run_timeseries(
    df: pd.DataFrame,
    measure: str = "Pedestrians",
    border: str = "US-Mexico Border",
    output_dir: Path = Path("outputs"),
    viz=None,
) -> dict:
    """Run STL decomposition and SARIMA forecasting."""
    from src.time_series import TimeSeriesAnalyzer

    logger.info("=" * 50)
    logger.info("STEP 5: Time Series Analysis")
    logger.info("=" * 50)

    analyzer = TimeSeriesAnalyzer(df, output_dir=output_dir / "timeseries")

    results = {}

    # STL for multiple measures
    stl_measures = ["Pedestrians", "Trucks", "Buses", "Personal Vehicles"]
    stl_results = {}
    for m in stl_measures:
        try:
            decomp = analyzer.stl_decompose(
                measure=m,
                border=border,
                start_date="2010-01-01",
            )
            stl_results[m] = decomp
            if viz is not None:
                viz.plot_stl_decomposition(decomp, measure=m)
        except Exception as e:
            logger.warning("STL failed for %s: %s", m, e)

    results["stl"] = stl_results

    # SARIMA for the primary measure
    try:
        sarima_result = analyzer.sarima_forecast(
            measure=measure,
            border=border,
            periods=12,
            start_date="2015-01-01",
        )
        results["sarima"] = sarima_result
        if viz is not None:
            viz.plot_sarima_forecast(sarima_result, measure=measure)

        forecast = sarima_result["forecast"]
        logger.info("SARIMA 12-month forecast for %s:", measure)
        for period, val in forecast.items():
            logger.info("  %s: %,.0f", period.strftime("%Y-%m"), val)

    except Exception as e:
        logger.warning("SARIMA failed for %s: %s", measure, e)

    # Stationarity tests
    try:
        analyzer.stationarity_tests(measure, border=border)
    except Exception as e:
        logger.warning("Stationarity test failed: %s", e)

    # Trend analysis
    try:
        trend = analyzer.trend_analysis(measure, border=border)
        covid = trend.get("covid_impact", {})
        if covid:
            logger.info(
                "Trend analysis - COVID impact on %s: %.1f%% drop in 2020 vs 2019",
                measure, covid.get("drop_pct", 0)
            )
    except Exception as e:
        logger.warning("Trend analysis failed: %s", e)

    return results


# ------------------------------------------------------------------
# Main entrypoint
# ------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Border Crossing Prediction - Data Science Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --all
  python main.py --eda
  python main.py --models --measure Trucks --border "US-Mexico Border"
  python main.py --timeseries --measure Pedestrians
  python main.py --all --data data/my_data.csv --output outputs/
        """,
    )

    # Pipeline steps
    parser.add_argument("--all", action="store_true", help="Run the full pipeline")
    parser.add_argument("--eda", action="store_true", help="Run exploratory data analysis")
    parser.add_argument("--preprocess", action="store_true", help="Run feature engineering only")
    parser.add_argument("--models", action="store_true", help="Train and evaluate ML models")
    parser.add_argument("--timeseries", action="store_true", help="Run STL and SARIMA analysis")

    # Data options
    parser.add_argument(
        "--data",
        default="data/Border_Crossing_Entry_Data.csv",
        help="Path to BTS CSV file (default: data/Border_Crossing_Entry_Data.csv)",
    )
    parser.add_argument(
        "--measure",
        default="Trucks",
        help="Crossing measure to model (default: Trucks)",
    )
    parser.add_argument(
        "--border",
        default="US-Mexico Border",
        help='Border to filter (default: "US-Mexico Border")',
    )
    parser.add_argument(
        "--output",
        default="outputs",
        help="Output directory for charts and models (default: outputs/)",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Skip visualization generation (faster)",
    )

    return parser.parse_args()


def main():
    args = parse_args()
    start_time = time.time()

    # Default to --all if no step specified
    run_all = args.all or not any([args.eda, args.preprocess, args.models, args.timeseries])

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("  BORDER CROSSING PREDICTION PIPELINE")
    print("  Abhishek Potpally - Portfolio Project")
    print("=" * 60)
    print(f"  Data file : {args.data}")
    print(f"  Measure   : {args.measure}")
    print(f"  Border    : {args.border}")
    print(f"  Output    : {output_dir}")
    print("=" * 60 + "\n")

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    from src.data_loader import BorderCrossingLoader

    data_path = Path(args.data)
    if not data_path.exists():
        logger.warning(
            "Data file not found at '%s'. Generating sample data ...", data_path
        )
        from generate_sample_data import generate_sample_data, save_sample_data
        df_sample = generate_sample_data()
        save_sample_data(df_sample, data_path)

    loader = BorderCrossingLoader(data_path)
    df = loader.load()

    # ------------------------------------------------------------------
    # Shared visualizer
    # ------------------------------------------------------------------
    from src.visualizations import Visualizer
    viz = None if args.no_viz else Visualizer(output_dir=output_dir / "figures")

    # ------------------------------------------------------------------
    # Run steps
    # ------------------------------------------------------------------
    eda_results = {}

    if run_all or args.eda:
        eda_results = run_eda(df, output_dir)
        if viz is not None:
            run_visualizations(df, eda_results, output_dir)

    fe = feature_df = X_train = X_test = y_train = y_test = None

    if run_all or args.preprocess or args.models:
        fe, feature_df, X_train, X_test, y_train, y_test = run_preprocessing(
            df, measure=args.measure, border=args.border
        )

    model_results = {}
    if run_all or args.models:
        if fe is None:
            fe, feature_df, X_train, X_test, y_train, y_test = run_preprocessing(
                df, measure=args.measure, border=args.border
            )
        model_results = run_models(
            fe, feature_df, X_train, X_test, y_train, y_test,
            output_dir=output_dir, viz=viz,
        )

    ts_results = {}
    if run_all or args.timeseries:
        ts_results = run_timeseries(
            df,
            measure=args.measure if args.timeseries else "Pedestrians",
            border=args.border,
            output_dir=output_dir,
            viz=viz,
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Total time: {elapsed:.1f}s")
    print(f"  Output dir: {output_dir.resolve()}")

    if model_results and "metrics" in model_results:
        print("\n  Model Metrics (Test Set):")
        for m in model_results["metrics"]:
            print(f"    {m['model']:<20} R2={m['r2']:.4f}  RMSE={m['rmse']:.4f}")

    if not args.no_viz:
        figures = list((output_dir / "figures").glob("*.html")) if (output_dir / "figures").exists() else []
        print(f"\n  Figures saved: {len(figures)} HTML files in {output_dir / 'figures'}")

    print("=" * 60 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

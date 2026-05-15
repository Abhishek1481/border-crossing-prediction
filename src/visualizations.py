"""
visualizations.py
-----------------
Plotly-based interactive visualizations for the border crossing project.

Charts produced:
  1. Monthly volume trends by border (line chart)
  2. COVID impact: 2019 vs 2020 side-by-side (bar chart)
  3. Seasonal heatmaps (month x year, color = volume)
  4. STL decomposition components (4-panel subplot)
  5. Model predictions vs actuals (line chart)
  6. Random Forest feature importance (horizontal bar)
  7. Top ports bar chart
  8. Mode breakdown donut chart
  9. Recovery trajectory post-COVID (line chart)
  10. SARIMA forecast with confidence interval

Usage:
    from src.visualizations import Visualizer
    viz = Visualizer(output_dir="outputs/figures")
    viz.plot_volume_trends(border_comparison_df)
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

logger = logging.getLogger(__name__)

# Color palette (accessible, consistent)
COLORS = {
    "mexico": "#E63946",
    "canada": "#457B9D",
    "trucks": "#2A9D8F",
    "buses": "#E9C46A",
    "pedestrians": "#F4A261",
    "personal_vehicles": "#264653",
    "pre_covid": "#6A994E",
    "covid": "#BC4749",
    "recovery": "#A7C957",
    "rf": "#3A86FF",
    "lasso": "#FF006E",
    "baseline": "#AAAAAA",
    "forecast": "#8338EC",
    "confidence": "rgba(131,56,236,0.15)",
}

MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

TEMPLATE = "plotly_white"


class Visualizer:
    """
    Generates and saves interactive Plotly charts.

    Parameters
    ----------
    output_dir : str or Path
        Directory to save HTML files.
    """

    def __init__(self, output_dir: str | Path = "outputs/figures"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Volume trends
    # ------------------------------------------------------------------

    def plot_volume_trends(self, border_df: pd.DataFrame) -> go.Figure:
        """
        Monthly total crossings by border over time.

        Parameters
        ----------
        border_df : pd.DataFrame
            Output of BorderCrossingEDA.border_comparison().
            Columns: period, Border, Value.
        """
        fig = go.Figure()

        for border, color_key in [("US-Mexico Border", "mexico"), ("US-Canada Border", "canada")]:
            sub = border_df[border_df["Border"] == border].sort_values("period")
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["period"],
                y=sub["Value"],
                name=border,
                line=dict(color=COLORS[color_key], width=2),
                mode="lines",
                hovertemplate="%{x|%b %Y}<br>Crossings: %{y:,.0f}<extra></extra>",
            ))

        # COVID shading
        fig.add_vrect(
            x0="2020-03-01", x1="2021-12-01",
            fillcolor="rgba(188, 71, 73, 0.1)",
            layer="below", line_width=0,
            annotation_text="COVID-19<br>Restrictions",
            annotation_position="top left",
            annotation_font_size=11,
        )

        fig.update_layout(
            title=dict(text="US Border Crossings: Monthly Volume by Border (1996-Present)", x=0.5),
            xaxis_title="Date",
            yaxis_title="Total Crossings",
            template=TEMPLATE,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        self._save(fig, "volume_trends.html")
        return fig

    # ------------------------------------------------------------------
    # 2. COVID impact (YoY bar chart)
    # ------------------------------------------------------------------

    def plot_covid_impact(
        self,
        covid_df: pd.DataFrame,
        measures: list[str] | None = None,
    ) -> go.Figure:
        """
        Year-over-year change in 2020 vs 2019 baseline by measure.

        Parameters
        ----------
        covid_df : pd.DataFrame
            Output of BorderCrossingEDA.covid_impact().
        measures : list of str, optional
        """
        if measures is None:
            measures = ["Trucks", "Buses", "Pedestrians", "Personal Vehicles", "Bus Passengers"]

        # Take annual average of monthly pct change
        col = "pct_change_2020_vs_2019"
        if col not in covid_df.columns:
            logger.warning("COVID impact column not found.")
            return go.Figure()

        agg = (
            covid_df[covid_df["Measure"].isin(measures)]
            .groupby("Measure", observed=True)[col]
            .mean()
            .reset_index()
            .sort_values(col)
        )

        colors_list = [
            COLORS["covid"] if v < 0 else COLORS["recovery"]
            for v in agg[col]
        ]

        fig = go.Figure(go.Bar(
            x=agg[col],
            y=agg["Measure"],
            orientation="h",
            marker_color=colors_list,
            text=[f"{v:.1f}%" for v in agg[col]],
            textposition="outside",
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        ))

        fig.update_layout(
            title=dict(text="COVID-19 Impact: 2020 vs 2019 Average Monthly Volume (% Change)", x=0.5),
            xaxis_title="Year-over-Year Change (%)",
            yaxis_title="Crossing Mode",
            template=TEMPLATE,
            shapes=[dict(type="line", x0=0, x1=0, y0=-0.5, y1=len(agg)-0.5,
                         line=dict(color="black", width=1, dash="dash"))],
        )
        self._save(fig, "covid_impact.html")
        return fig

    # ------------------------------------------------------------------
    # 3. Seasonal heatmap
    # ------------------------------------------------------------------

    def plot_seasonal_heatmap(
        self,
        df: pd.DataFrame,
        measure: str = "Pedestrians",
        border: str | None = "US-Mexico Border",
        start_year: int = 2010,
    ) -> go.Figure:
        """
        Heatmap of monthly crossings: rows = year, columns = month.

        Parameters
        ----------
        df : pd.DataFrame
            Raw cleaned dataframe from data_loader.
        measure, border, start_year : filter parameters.
        """
        mask = df["Measure"] == measure
        if border:
            mask &= df["Border"] == border

        sub = df[mask & (df["year"] >= start_year)].copy()
        pivot = sub.groupby(["year", "month"], observed=True)["Value"].sum().unstack("month")
        pivot.columns = MONTH_NAMES[:len(pivot.columns)]

        fig = go.Figure(go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=pivot.index.tolist(),
            colorscale="YlOrRd",
            hovertemplate="Year=%{y}, Month=%{x}<br>Crossings=%{z:,.0f}<extra></extra>",
            colorbar=dict(title="Crossings"),
        ))

        border_label = f" ({border})" if border else ""
        fig.update_layout(
            title=dict(text=f"Seasonal Heatmap: {measure}{border_label}", x=0.5),
            xaxis_title="Month",
            yaxis_title="Year",
            template=TEMPLATE,
        )
        safe_name = measure.replace(" ", "_").lower()
        self._save(fig, f"seasonal_heatmap_{safe_name}.html")
        return fig

    # ------------------------------------------------------------------
    # 4. STL decomposition
    # ------------------------------------------------------------------

    def plot_stl_decomposition(self, decomp: dict, measure: str) -> go.Figure:
        """
        4-panel subplot: observed, trend, seasonal, residual.

        Parameters
        ----------
        decomp : dict
            Output of TimeSeriesAnalyzer.stl_decompose().
        measure : str
            Used for title.
        """
        ts = decomp["series"]
        dates = ts.index

        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=["Observed", "Trend", "Seasonal", "Residual"],
            shared_xaxes=True,
            vertical_spacing=0.06,
        )

        components = [
            ("observed", ts.values, COLORS["pedestrians"]),
            ("trend", decomp["trend"].values, COLORS["mexico"]),
            ("seasonal", decomp["seasonal"].values, COLORS["canada"]),
            ("residual", decomp["residual"].values, COLORS["baseline"]),
        ]

        for i, (name, values, color) in enumerate(components, 1):
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=values,
                    name=name.capitalize(),
                    line=dict(color=color, width=1.5),
                    mode="lines",
                    hovertemplate=f"{name.capitalize()}: %{{y:,.0f}}<extra></extra>",
                ),
                row=i, col=1,
            )

        # Shade COVID period on all panels
        for i in range(1, 5):
            fig.add_vrect(
                x0="2020-03-01", x1="2021-12-01",
                fillcolor="rgba(188,71,73,0.1)",
                layer="below", line_width=0,
                row=i, col=1,
            )

        stats = decomp.get("stats", {})
        ss = stats.get("seasonal_strength", "N/A")
        ts_val = stats.get("trend_strength", "N/A")
        subtitle = f"Seasonal strength={ss:.3f}, Trend strength={ts_val:.3f}" if isinstance(ss, float) else ""

        fig.update_layout(
            title=dict(
                text=f"STL Decomposition: {measure}<br><sup>{subtitle}</sup>",
                x=0.5,
            ),
            template=TEMPLATE,
            height=700,
            showlegend=False,
        )

        safe_name = measure.replace(" ", "_").lower()
        self._save(fig, f"stl_{safe_name}.html")
        return fig

    # ------------------------------------------------------------------
    # 5. Model predictions vs actuals
    # ------------------------------------------------------------------

    def plot_predictions_vs_actuals(
        self,
        test_periods: pd.DatetimeIndex,
        y_test: np.ndarray,
        predictions: dict[str, np.ndarray],
        log_transformed: bool = True,
    ) -> go.Figure:
        """
        Overlay actual values with predictions from multiple models.

        Parameters
        ----------
        test_periods : DatetimeIndex
        y_test : np.ndarray
        predictions : dict mapping model name -> predicted array
        log_transformed : bool
            If True, apply expm1 before plotting.
        """
        fig = go.Figure()

        def maybe_exp(arr):
            return np.expm1(arr) if log_transformed else arr

        fig.add_trace(go.Scatter(
            x=test_periods,
            y=maybe_exp(y_test),
            name="Actual",
            line=dict(color="black", width=2.5),
            mode="lines+markers",
            marker=dict(size=5),
        ))

        model_colors = {
            "Random Forest": COLORS["rf"],
            "Lasso": COLORS["lasso"],
            "Naive Baseline": COLORS["baseline"],
        }

        for model_name, pred in predictions.items():
            color = model_colors.get(model_name, "#888888")
            fig.add_trace(go.Scatter(
                x=test_periods,
                y=maybe_exp(pred),
                name=model_name,
                line=dict(color=color, width=2, dash="dash" if model_name == "Naive Baseline" else "solid"),
                mode="lines",
            ))

        fig.update_layout(
            title=dict(text="Model Predictions vs Actual Crossings (Test Set)", x=0.5),
            xaxis_title="Date",
            yaxis_title="Crossings",
            template=TEMPLATE,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        self._save(fig, "predictions_vs_actuals.html")
        return fig

    # ------------------------------------------------------------------
    # 6. Feature importance
    # ------------------------------------------------------------------

    def plot_feature_importance(self, importance_series: pd.Series, top_n: int = 20) -> go.Figure:
        """
        Horizontal bar chart of Random Forest feature importances.

        Parameters
        ----------
        importance_series : pd.Series
            Feature name index, importance values. Sorted descending.
        top_n : int
        """
        top = importance_series.head(top_n).sort_values()

        # Color bars by feature group
        def get_color(feat):
            if "lag" in feat:
                return COLORS["mexico"]
            elif "roll" in feat or "yoy" in feat:
                return COLORS["canada"]
            elif "month" in feat or "quarter" in feat or "q" in feat:
                return COLORS["buses"]
            elif "covid" in feat:
                return COLORS["covid"]
            else:
                return COLORS["baseline"]

        colors_list = [get_color(f) for f in top.index]

        fig = go.Figure(go.Bar(
            x=top.values,
            y=top.index,
            orientation="h",
            marker_color=colors_list,
            text=[f"{v:.4f}" for v in top.values],
            textposition="outside",
        ))

        fig.update_layout(
            title=dict(text=f"Random Forest Feature Importance (Top {top_n})", x=0.5),
            xaxis_title="Importance",
            yaxis_title="Feature",
            template=TEMPLATE,
            height=max(400, top_n * 25),
        )
        self._save(fig, "feature_importance.html")
        return fig

    # ------------------------------------------------------------------
    # 7. Top ports bar chart
    # ------------------------------------------------------------------

    def plot_top_ports(self, top_ports_df: pd.DataFrame, n: int = 15) -> go.Figure:
        """
        Horizontal bar chart of top ports by total crossing volume.

        Parameters
        ----------
        top_ports_df : pd.DataFrame
            Output of BorderCrossingEDA.top_ports().
        """
        df = top_ports_df.head(n).sort_values("Value")

        colors_list = [
            COLORS["mexico"] if b == "US-Mexico Border" else COLORS["canada"]
            for b in df["Border"]
        ]

        fig = go.Figure(go.Bar(
            x=df["Value"] / 1_000_000,
            y=df["Port Name"] + " (" + df["State"] + ")",
            orientation="h",
            marker_color=colors_list,
            text=[f"{v/1e6:.1f}M" for v in df["Value"]],
            textposition="outside",
            hovertemplate="%{y}<br>Total: %{x:.1f}M crossings<extra></extra>",
        ))

        # Custom legend
        from plotly.graph_objects import Scatter
        fig.add_trace(Scatter(x=[None], y=[None], mode="markers",
                               marker=dict(color=COLORS["mexico"], size=10, symbol="square"),
                               name="US-Mexico"))
        fig.add_trace(Scatter(x=[None], y=[None], mode="markers",
                               marker=dict(color=COLORS["canada"], size=10, symbol="square"),
                               name="US-Canada"))

        fig.update_layout(
            title=dict(text=f"Top {n} US Border Crossing Ports by Total Volume", x=0.5),
            xaxis_title="Total Crossings (Millions)",
            yaxis_title="Port",
            template=TEMPLATE,
            height=max(400, n * 30),
            showlegend=True,
        )
        self._save(fig, "top_ports.html")
        return fig

    # ------------------------------------------------------------------
    # 8. Mode breakdown donut
    # ------------------------------------------------------------------

    def plot_mode_breakdown(self, measure_df: pd.DataFrame, border: str = "US-Mexico Border") -> go.Figure:
        """
        Donut chart of crossing volume by mode (measure).

        Parameters
        ----------
        measure_df : pd.DataFrame
            Output of BorderCrossingEDA.measure_breakdown().
        """
        sub = measure_df[measure_df["Border"] == border].sort_values("Value", ascending=False)

        fig = go.Figure(go.Pie(
            labels=sub["Measure"],
            values=sub["Value"],
            hole=0.4,
            hovertemplate="%{label}<br>%{value:,.0f} crossings<br>%{percent}<extra></extra>",
        ))

        fig.update_layout(
            title=dict(text=f"Crossing Mode Breakdown: {border}", x=0.5),
            template=TEMPLATE,
        )
        safe_border = border.replace(" ", "_").replace("-", "_").lower()
        self._save(fig, f"mode_breakdown_{safe_border}.html")
        return fig

    # ------------------------------------------------------------------
    # 9. Recovery trajectory
    # ------------------------------------------------------------------

    def plot_recovery_trajectory(
        self,
        df: pd.DataFrame,
        measures: list[str] | None = None,
        border: str = "US-Mexico Border",
    ) -> go.Figure:
        """
        Index monthly volumes to Jan 2020 = 100 to compare recovery rates.

        Parameters
        ----------
        df : pd.DataFrame
            Raw cleaned dataframe.
        measures : list of str, optional
        border : str
        """
        if measures is None:
            measures = ["Trucks", "Pedestrians", "Buses", "Personal Vehicles"]

        fig = go.Figure()

        palette = [COLORS["trucks"], COLORS["pedestrians"], COLORS["buses"], COLORS["personal_vehicles"]]

        for i, measure in enumerate(measures):
            mask = (df["Measure"] == measure)
            if border:
                mask &= df["Border"] == border

            sub = (
                df[mask & (df["year"] >= 2019)]
                .groupby("period", observed=True)["Value"]
                .sum()
                .reset_index()
                .sort_values("period")
            )

            # Index to Jan 2020
            baseline_row = sub[sub["period"] == pd.Timestamp("2020-01-01")]
            if baseline_row.empty:
                # Use first available 2020 value
                baseline_row = sub[sub["period"].dt.year == 2020].head(1)
            if baseline_row.empty:
                continue

            baseline_val = baseline_row["Value"].values[0]
            if baseline_val == 0:
                continue

            sub["index"] = sub["Value"] / baseline_val * 100

            color = palette[i % len(palette)]
            fig.add_trace(go.Scatter(
                x=sub["period"],
                y=sub["index"],
                name=measure,
                line=dict(color=color, width=2),
                mode="lines",
                hovertemplate=f"{measure}: %{{y:.1f}} (index)<extra></extra>",
            ))

        # Baseline at 100
        fig.add_hline(y=100, line_dash="dash", line_color="gray",
                      annotation_text="Jan 2020 baseline", annotation_position="bottom right")

        # COVID shading
        fig.add_vrect(
            x0="2020-03-01", x1="2021-12-01",
            fillcolor="rgba(188,71,73,0.1)",
            layer="below", line_width=0,
            annotation_text="COVID-19", annotation_position="top left",
        )

        fig.update_layout(
            title=dict(text=f"COVID-19 Recovery Trajectory by Crossing Mode ({border})", x=0.5),
            xaxis_title="Date",
            yaxis_title="Index (Jan 2020 = 100)",
            template=TEMPLATE,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        self._save(fig, "recovery_trajectory.html")
        return fig

    # ------------------------------------------------------------------
    # 10. SARIMA forecast
    # ------------------------------------------------------------------

    def plot_sarima_forecast(self, sarima_result: dict, measure: str, n_history: int = 60) -> go.Figure:
        """
        Plot historical data + SARIMA forecast with confidence interval.

        Parameters
        ----------
        sarima_result : dict
            Output of TimeSeriesAnalyzer.sarima_forecast().
        measure : str
        n_history : int
            Number of historical months to display before the forecast.
        """
        ts = sarima_result["series"]
        forecast = sarima_result["forecast"]
        conf_int = sarima_result["conf_int"]
        aic = sarima_result.get("aic", "N/A")

        # Trim history for readability
        ts_display = ts.tail(n_history)

        fig = go.Figure()

        # Historical
        fig.add_trace(go.Scatter(
            x=ts_display.index,
            y=ts_display.values,
            name="Historical",
            line=dict(color="black", width=2),
            mode="lines",
        ))

        # Forecast line
        fig.add_trace(go.Scatter(
            x=forecast.index,
            y=forecast.values,
            name="SARIMA Forecast",
            line=dict(color=COLORS["forecast"], width=2.5, dash="dash"),
            mode="lines",
        ))

        # Confidence interval
        fig.add_trace(go.Scatter(
            x=list(conf_int.index) + list(conf_int.index[::-1]),
            y=list(conf_int.iloc[:, 1]) + list(conf_int.iloc[:, 0])[::-1],
            fill="toself",
            fillcolor=COLORS["confidence"],
            line=dict(color="rgba(0,0,0,0)"),
            name="95% Confidence Interval",
        ))

        aic_label = f"{aic:.1f}" if isinstance(aic, float) else str(aic)
        fig.update_layout(
            title=dict(
                text=f"SARIMA Forecast: {measure} Crossings<br><sup>AIC={aic_label}</sup>",
                x=0.5,
            ),
            xaxis_title="Date",
            yaxis_title="Crossings",
            template=TEMPLATE,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        safe_name = measure.replace(" ", "_").lower()
        self._save(fig, f"sarima_forecast_{safe_name}.html")
        return fig

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def _save(self, fig: go.Figure, filename: str) -> None:
        path = self.output_dir / filename
        fig.write_html(str(path))
        logger.info("Chart saved: %s", path)

    def save_static(self, fig: go.Figure, filename: str, width: int = 1200, height: int = 600) -> None:
        """Save as static PNG (requires kaleido)."""
        path = self.output_dir / filename
        try:
            fig.write_image(str(path), width=width, height=height)
            logger.info("Static chart saved: %s", path)
        except Exception as e:
            logger.warning("Could not save static image (kaleido required): %s", e)


if __name__ == "__main__":
    print("Visualizer module loaded. Import and use Visualizer class.")
    print("Run main.py --all to generate all charts.")

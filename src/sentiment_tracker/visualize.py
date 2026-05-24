"""
visualize.py — all Plotly charts, saved as standalone HTML files.

Chart inventory
---------------
1. sentiment_trend()   — % positive over time + rolling average
2. volume_sentiment()  — tweet volume (bar) + sentiment (line), dual axis
3. distribution()      — overall positive / negative share (bar/donut)
4. confusion_heatmap() — evaluation confusion matrix as a heatmap
5. top_terms()         — top positive / negative TF-IDF coefficient terms

All charts are interactive (hover, zoom, pan) and saved as self-contained
HTML files that open in any browser without a server.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import config

logger = logging.getLogger(__name__)


def _ensure_outputs() -> None:
    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig: go.Figure, filename: str, title: str) -> Path:
    _ensure_outputs()
    path = config.OUTPUTS_DIR / filename
    fig.write_html(str(path))
    logger.info("Saved chart '%s' -> %s", title, path)
    return path


# ---------------------------------------------------------------------------
# 1. Sentiment trend over time
# ---------------------------------------------------------------------------

def sentiment_trend(
    df: pd.DataFrame,
    resample: str = config.DEFAULT_RESAMPLE,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Line chart: % positive per period + 7-day rolling average.

    WHY resample?
      Raw tweet-level sentiment is noisy (one angry tweet at midnight tanks
      a whole "day").  Resampling to daily/weekly averages reveals the
      underlying trend that individual posts obscure.

    WHY a rolling average on top of daily?
      Even daily means can be spiky on low-volume days.  A 7-day rolling
      mean smooths week-level noise and makes multi-week trends obvious.

    Parameters
    ----------
    df       : DataFrame with ``timestamp`` and ``sentiment`` (0/1) columns.
    resample : Pandas offset alias — "D" daily, "W" weekly.
    """
    required = {"timestamp", "sentiment"}
    if not required.issubset(df.columns):
        raise ValueError(f"DataFrame must have columns {required}; got {set(df.columns)}")

    ts = df[["timestamp", "sentiment"]].copy()
    ts["timestamp"] = pd.to_datetime(ts["timestamp"])
    ts = ts.dropna(subset=["timestamp"])
    ts = ts.set_index("timestamp").sort_index()

    # % positive per period
    period = ts["sentiment"].resample(resample).mean() * 100
    period.name = "pct_positive"
    period_df = period.reset_index()

    # Rolling average (on daily data, regardless of chosen resample)
    daily = ts["sentiment"].resample("D").mean() * 100
    rolling = daily.rolling(window=config.ROLLING_WINDOW, min_periods=1).mean()
    rolling_df = rolling.reset_index()
    rolling_df.columns = ["timestamp", "rolling_avg"]

    # Shift-event marker (demo only)
    from datetime import datetime, timedelta  # noqa: PLC0415
    start = ts.index.min()
    event_date = start + timedelta(days=config.DEMO_SHIFT_DAY)

    fig = go.Figure()

    # Bar for the period average
    freq_label = "Weekly" if resample == "W" else "Daily"
    fig.add_trace(go.Bar(
        x=period_df["timestamp"],
        y=period_df["pct_positive"],
        name=f"{freq_label} % Positive",
        marker_color=config.COLOR_POSITIVE,
        opacity=0.55,
        hovertemplate="<b>%{x|%b %d}</b><br>% Positive: %{y:.1f}%<extra></extra>",
    ))

    # Rolling average line
    fig.add_trace(go.Scatter(
        x=rolling_df["timestamp"],
        y=rolling_df["rolling_avg"],
        name=f"{config.ROLLING_WINDOW}-Day Rolling Avg",
        mode="lines",
        line=dict(color="#2980b9", width=2.5),
        hovertemplate="<b>%{x|%b %d}</b><br>Rolling Avg: %{y:.1f}%<extra></extra>",
    ))

    # Sentiment-shift event marker — pass as ISO string to avoid a
    # Plotly 6.x / pandas incompatibility with Timestamp arithmetic.
    event_str = event_date.strftime("%Y-%m-%d")
    fig.add_vline(
        x=event_str,
        line_width=2,
        line_dash="dash",
        line_color="#e67e22",
    )
    fig.add_annotation(
        x=event_str,
        y=95,
        text="Product Launch",
        showarrow=False,
        font=dict(size=12, color="#e67e22"),
        xanchor="left",
    )

    fig.update_layout(
        title="<b>Sentiment Trend Over Time</b><br><sup>% of tweets classified as positive per period</sup>",
        xaxis_title="Date",
        yaxis_title="% Positive",
        yaxis=dict(range=[0, 100], ticksuffix="%"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#ecf0f1")
    fig.update_yaxes(showgrid=True, gridcolor="#ecf0f1")

    return _save(fig, "sentiment_trend.html", "Sentiment Trend", )


# ---------------------------------------------------------------------------
# 2. Volume + sentiment combo (dual axis)
# ---------------------------------------------------------------------------

def volume_sentiment(
    df: pd.DataFrame,
    resample: str = config.DEFAULT_RESAMPLE,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Dual-axis chart: tweet volume (bars, left axis) + % positive (line, right axis).

    WHY dual axis?
      A surge in tweet volume often accompanies breaking news or events.
      Seeing volume and sentiment together reveals whether a spike in activity
      is celebratory or critical — answering "how many people are talking AND
      what are they saying?"
    """
    ts = df[["timestamp", "sentiment"]].copy()
    ts["timestamp"] = pd.to_datetime(ts["timestamp"])
    ts = ts.dropna(subset=["timestamp"]).set_index("timestamp").sort_index()

    volume   = ts["sentiment"].resample(resample).count()
    pct_pos  = ts["sentiment"].resample(resample).mean() * 100

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=volume.index,
            y=volume.values,
            name="Tweet Volume",
            marker_color="#bdc3c7",
            opacity=0.7,
            hovertemplate="<b>%{x|%b %d}</b><br>Volume: %{y}<extra></extra>",
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=pct_pos.index,
            y=pct_pos.values,
            name="% Positive",
            mode="lines+markers",
            line=dict(color=config.COLOR_POSITIVE, width=2),
            marker=dict(size=4),
            hovertemplate="<b>%{x|%b %d}</b><br>% Positive: %{y:.1f}%<extra></extra>",
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title="<b>Tweet Volume & Sentiment</b><br><sup>Activity spikes vs. mood swings</sup>",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="Date", showgrid=True, gridcolor="#ecf0f1")
    fig.update_yaxes(title_text="Tweet Count", secondary_y=False,
                     showgrid=True, gridcolor="#ecf0f1")
    fig.update_yaxes(title_text="% Positive", secondary_y=True,
                     range=[0, 100], ticksuffix="%", showgrid=False)

    return _save(fig, "volume_sentiment.html", "Volume + Sentiment")


# ---------------------------------------------------------------------------
# 3. Overall sentiment distribution
# ---------------------------------------------------------------------------

def distribution(df: pd.DataFrame) -> Path:
    """
    Bar + donut showing overall positive/negative split.
    """
    counts = df["sentiment"].value_counts()
    pos = int(counts.get(1, 0))
    neg = int(counts.get(0, 0))
    total = pos + neg

    labels = ["Positive", "Negative"]
    values = [pos, neg]
    colors = [config.COLOR_POSITIVE, config.COLOR_NEGATIVE]

    fig = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "xy"}, {"type": "domain"}]],
        subplot_titles=["Tweet Count", "Share (%)"],
    )

    # Bar chart
    fig.add_trace(
        go.Bar(
            x=labels, y=values,
            marker_color=colors,
            text=values, textposition="outside",
            hovertemplate="%{x}: %{y}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=1,
    )

    # Donut
    fig.add_trace(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.5,
            marker_colors=colors,
            hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
        ),
        row=1, col=2,
    )

    fig.update_layout(
        title=f"<b>Sentiment Distribution</b><br><sup>{total:,} tweets analysed</sup>",
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig.update_yaxes(showgrid=True, gridcolor="#ecf0f1", row=1, col=1)

    return _save(fig, "distribution.html", "Distribution")


# ---------------------------------------------------------------------------
# 4. Confusion matrix heatmap
# ---------------------------------------------------------------------------

def confusion_heatmap(cm: np.ndarray, output_filename: str = "confusion_matrix.html") -> Path:
    """
    Render a 2×2 confusion matrix as an annotated Plotly heatmap.

    Layout:
                    Predicted Neg | Predicted Pos
    Actual Neg  |  TN            |  FP
    Actual Pos  |  FN            |  TP

    Colour scale: higher count = darker.
    """
    labels = ["Negative", "Positive"]

    # Normalise to percentages for the text annotation
    cm_norm = cm.astype(float) / cm.sum() * 100

    annotations = []
    for i in range(2):
        for j in range(2):
            annotations.append(dict(
                text=f"<b>{cm[i, j]:,}</b><br>{cm_norm[i, j]:.1f}%",
                x=labels[j], y=labels[i],
                xref="x", yref="y",
                showarrow=False,
                font=dict(size=14, color="white" if cm[i, j] > cm.max() / 2 else "black"),
            ))

    fig = go.Figure(go.Heatmap(
        z=cm[::-1],                         # flip so Positive is on top
        x=labels,
        y=labels[::-1],
        colorscale="Blues",
        showscale=True,
        hovertemplate=(
            "Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
        ),
    ))

    # Re-add annotations for flipped axes
    for ann in annotations:
        ann["y"] = labels[1 - labels.index(ann["y"])]
    fig.update_layout(annotations=annotations)

    fig.update_layout(
        title="<b>Confusion Matrix</b><br><sup>How often the model is right/wrong per class</sup>",
        xaxis_title="Predicted Label",
        yaxis_title="True Label",
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    return _save(fig, output_filename, "Confusion Matrix")


# ---------------------------------------------------------------------------
# 5. Top positive / negative terms
# ---------------------------------------------------------------------------

def top_terms(
    vectorizer,
    classifier,
    n: int = 20,
    output_filename: str = "top_terms.html",
) -> Optional[Path]:
    """
    Horizontal bar chart of top-N positive and negative model coefficients.

    WHY is this valuable?
      TF-IDF + LogisticRegression assigns a weight (coefficient) to each
      feature.  The most positive coefficients are the tokens the model
      learned are strongly associated with positive sentiment; most negative
      with negative.  This is model interpretability in its simplest form —
      a window into what the model "thinks" sentiment looks like.

    Only available for LogisticRegression and LinearSVC (which have coef_).
    MultinomialNB uses feature_log_prob_ — handled separately.
    """
    # Extract coefficients
    try:
        if hasattr(classifier, "coef_"):
            coefs = classifier.coef_.flatten()
        elif hasattr(classifier, "calibrated_classifiers_"):
            # CalibratedClassifierCV wrapping LinearSVC
            inner = classifier.calibrated_classifiers_[0].estimator
            coefs = inner.coef_.flatten()
        elif hasattr(classifier, "feature_log_prob_"):
            # MultinomialNB: difference in log-probs as a proxy for "importance"
            coefs = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
        else:
            logger.warning("Classifier has no interpretable coefficients — skipping top_terms chart")
            return None
    except Exception as exc:
        logger.warning("Could not extract coefficients: %s", exc)
        return None

    feature_names = vectorizer.get_feature_names_out()
    coef_series = pd.Series(coefs, index=feature_names)

    top_pos = coef_series.nlargest(n)
    top_neg = coef_series.nsmallest(n)

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=[
            f"Top {n} Positive Features",
            f"Top {n} Negative Features",
        ],
    )

    fig.add_trace(
        go.Bar(
            y=top_pos.index,
            x=top_pos.values,
            orientation="h",
            marker_color=config.COLOR_POSITIVE,
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Bar(
            y=top_neg.index,
            x=top_neg.values,
            orientation="h",
            marker_color=config.COLOR_NEGATIVE,
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=2,
    )

    fig.update_layout(
        title="<b>Most Influential Terms</b><br><sup>Model coefficients — higher = stronger signal for that class</sup>",
        height=600,
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    for col in (1, 2):
        fig.update_yaxes(autorange="reversed", row=1, col=col)
        fig.update_xaxes(showgrid=True, gridcolor="#ecf0f1", row=1, col=col)

    return _save(fig, output_filename, "Top Terms")

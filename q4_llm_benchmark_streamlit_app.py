import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

# ============================================================
# Page setup
# ============================================================

st.set_page_config(
    page_title="LLM Benchmark Analysis",
    page_icon="📊",
    layout="wide"
)

DEFAULT_CSV = Path(__file__).with_name("helm_benchmark_results.csv")

REQUIRED_COLUMNS = ["Model", "MMLU - EM", "GSM8K - EM"]


# ============================================================
# Helper functions
# ============================================================

@st.cache_data
def load_and_clean_data(file):
    """
    Load the benchmark dataset and clean it.

    In the homework, some missing values may be represented by "-".
    We convert these values to NaN and then convert metric columns to numeric.
    """
    df = pd.read_csv(file)

    # Convert dash-style missing values into standard missing values
    df = df.replace(["-", "–", "—", ""], np.nan)

    # Convert every non-model column to numeric when possible
    for col in df.columns:
        if col != "Model":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def get_numeric_columns(df):
    """Return numeric benchmark columns."""
    return [
        col for col in df.columns
        if col != "Model" and pd.api.types.is_numeric_dtype(df[col])
    ]


def make_summary_table(df, columns):
    """
    Compute summary statistics required by the homework:
    mean, median, min, max, and standard deviation.
    """
    valid_columns = [col for col in columns if col in df.columns]

    if len(valid_columns) == 0:
        return pd.DataFrame()

    summary = df[valid_columns].agg(
        ["count", "mean", "median", "min", "max", "std"]
    ).T

    summary = summary.rename(columns={
        "count": "Count",
        "mean": "Mean",
        "median": "Median",
        "min": "Min",
        "max": "Max",
        "std": "Standard deviation"
    })

    return summary


def custom_bootstrap_medians(values, n_bootstrap=2000, seed=42):
    """
    Custom bootstrap implementation from scratch using NumPy.

    This follows the homework requirement:
    - do not use scipy.stats.bootstrap
    - resample with replacement
    - compute the median for each bootstrap sample
    """
    rng = np.random.default_rng(seed)

    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]

    n = len(values)

    bootstrap_medians = np.empty(n_bootstrap)

    for i in range(n_bootstrap):
        bootstrap_sample = rng.choice(values, size=n, replace=True)
        bootstrap_medians[i] = np.median(bootstrap_sample)

    return bootstrap_medians


def percentile_bootstrap_ci(bootstrap_statistics, confidence_level=0.95):
    """
    Percentile bootstrap confidence interval.

    For 95% CI, this takes the 2.5th and 97.5th percentiles.
    """
    alpha = 1 - confidence_level

    lower = np.percentile(bootstrap_statistics, 100 * alpha / 2)
    upper = np.percentile(bootstrap_statistics, 100 * (1 - alpha / 2))

    return lower, upper


def add_mean_median_lines(fig, values):
    """Add vertical mean and median lines to a histogram."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]

    if len(values) == 0:
        return fig

    mean_value = np.mean(values)
    median_value = np.median(values)

    fig.add_vline(
        x=mean_value,
        line_dash="dash",
        annotation_text=f"Mean = {mean_value:.3f}",
        annotation_position="top"
    )

    fig.add_vline(
        x=median_value,
        line_dash="dot",
        annotation_text=f"Median = {median_value:.3f}",
        annotation_position="bottom"
    )

    return fig


def add_manual_trendline(fig, data, x_col, y_col):
    """
    Add a simple linear trendline using NumPy only.
    This avoids requiring statsmodels.
    """
    clean_data = data[[x_col, y_col]].dropna()

    if len(clean_data) < 2:
        return fig

    x = clean_data[x_col].to_numpy()
    y = clean_data[y_col].to_numpy()

    slope, intercept = np.polyfit(x, y, 1)

    x_line = np.linspace(x.min(), x.max(), 100)
    y_line = slope * x_line + intercept

    fig.add_scatter(
        x=x_line,
        y=y_line,
        mode="lines",
        name="Trendline"
    )

    return fig


# ============================================================
# Load dataset
# ============================================================

st.title("Question 4 -- LLM Benchmark Analysis")
st.caption("Professional Streamlit app for EDA, visualization, custom bootstrap, and percentile bootstrap confidence interval.")

uploaded_file = st.sidebar.file_uploader(
    "Upload helm_benchmark_results.csv",
    type=["csv"]
)

if uploaded_file is not None:
    data_source = uploaded_file
    st.sidebar.success("Using uploaded CSV file.")
elif DEFAULT_CSV.exists():
    data_source = DEFAULT_CSV
    st.sidebar.success(f"Using local file: {DEFAULT_CSV.name}")
else:
    st.error("Could not find helm_benchmark_results.csv. Please upload it from the sidebar.")
    st.stop()

df = load_and_clean_data(data_source)

missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]

if len(missing_columns) > 0:
    st.error(f"The dataset is missing required columns: {missing_columns}")
    st.stop()

numeric_columns = get_numeric_columns(df)

if len(numeric_columns) == 0:
    st.error("No numeric benchmark columns were found after cleaning.")
    st.stop()


# ============================================================
# Sidebar filters
# ============================================================

st.sidebar.header("Data Filters")

working_df = df.copy()

search_text = st.sidebar.text_input("Search model name")

if search_text.strip() != "":
    working_df = working_df[
        working_df["Model"].astype(str).str.contains(
            search_text.strip(),
            case=False,
            na=False
        )
    ]

filter_metric = st.sidebar.selectbox(
    "Metric used for filtering",
    options=numeric_columns,
    index=numeric_columns.index("MMLU - EM") if "MMLU - EM" in numeric_columns else 0
)

subset_mode = st.sidebar.radio(
    "Choose subset",
    [
        "All cleaned data",
        "Top N by metric",
        "Bottom N by metric",
        "Random N models",
        "Score range",
        "Manual model selection"
    ]
)

if subset_mode == "Top N by metric":
    valid_df = working_df.dropna(subset=[filter_metric])
    max_n = max(1, len(valid_df))
    n = st.sidebar.slider("N", 1, max_n, min(20, max_n))
    working_df = valid_df.nlargest(n, filter_metric)

elif subset_mode == "Bottom N by metric":
    valid_df = working_df.dropna(subset=[filter_metric])
    max_n = max(1, len(valid_df))
    n = st.sidebar.slider("N", 1, max_n, min(20, max_n))
    working_df = valid_df.nsmallest(n, filter_metric)

elif subset_mode == "Random N models":
    max_n = max(1, len(working_df))
    n = st.sidebar.slider("N", 1, max_n, min(20, max_n))
    seed = st.sidebar.number_input("Random seed", min_value=0, value=42, step=1)
    working_df = working_df.sample(n=n, random_state=int(seed))

elif subset_mode == "Score range":
    valid_values = working_df[filter_metric].dropna()

    if len(valid_values) > 0:
        min_value = float(valid_values.min())
        max_value = float(valid_values.max())

        selected_range = st.sidebar.slider(
            "Score range",
            min_value=min_value,
            max_value=max_value,
            value=(min_value, max_value)
        )

        working_df = working_df[
            working_df[filter_metric].between(
                selected_range[0],
                selected_range[1],
                inclusive="both"
            )
        ]

elif subset_mode == "Manual model selection":
    model_options = working_df["Model"].dropna().astype(str).tolist()

    selected_models = st.sidebar.multiselect(
        "Select models",
        options=model_options,
        default=model_options[:min(10, len(model_options))]
    )

    working_df = working_df[
        working_df["Model"].astype(str).isin(selected_models)
    ]

st.sidebar.markdown("---")
st.sidebar.write(f"Current subset size: **{len(working_df)} models**")


# ============================================================
# Tabs
# ============================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. EDA",
    "2. Visualizations",
    "3. Model Comparison",
    "4. Bootstrap CI",
    "5. Copyable Report"
])


# ============================================================
# Tab 1: EDA
# ============================================================

with tab1:
    st.header("1. Exploratory Data Analysis")

    st.markdown("""
    **Lecture connection:** This part is based on Lecture 1.  
    It follows the EDA workflow: load the data, inspect the data structure,
    clean missing values, convert metric columns to numeric values, and compute
    summary statistics.
    """)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Original rows", df.shape[0])
    c2.metric("Current rows", working_df.shape[0])
    c3.metric("Columns", df.shape[1])
    c4.metric("Numeric metrics", len(numeric_columns))

    st.subheader("Current Data Preview")
    st.dataframe(working_df, use_container_width=True)

    st.subheader("Missing Values")
    missing_values = working_df.isna().sum().reset_index()
    missing_values.columns = ["Column", "Missing values"]
    st.dataframe(missing_values, use_container_width=True)

    st.subheader("Required Summary Statistics")

    required_metrics = ["MMLU - EM", "GSM8K - EM"]
    summary = make_summary_table(working_df, required_metrics)

    st.dataframe(summary.style.format("{:.4f}"), use_container_width=True)

    st.download_button(
        label="Download current filtered data",
        data=working_df.to_csv(index=False).encode("utf-8"),
        file_name="filtered_llm_benchmark_results.csv",
        mime="text/csv"
    )


# ============================================================
# Tab 2: Visualizations
# ============================================================

with tab2:
    st.header("2. Visualizations")

    st.markdown("""
    **Lecture connection:** This part is based on Lecture 1.  
    The histogram is used for univariate analysis of a numerical variable.
    The scatter plot is used for bivariate analysis between two numerical variables.
    """)

    st.subheader("Histogram of MMLU - EM")

    hist_metric = st.selectbox(
        "Histogram metric",
        options=numeric_columns,
        index=numeric_columns.index("MMLU - EM") if "MMLU - EM" in numeric_columns else 0
    )

    bins = st.slider("Number of histogram bins", 5, 50, 15)

    hist_values = working_df[hist_metric].dropna()

    if len(hist_values) == 0:
        st.warning("No valid values for the selected histogram metric.")
    else:
        fig_hist = px.histogram(
            working_df,
            x=hist_metric,
            nbins=bins,
            marginal="box",
            hover_data=["Model"],
            title=f"Distribution of {hist_metric}"
        )

        fig_hist = add_mean_median_lines(fig_hist, hist_values)

        fig_hist.update_layout(
            xaxis_title=hist_metric,
            yaxis_title="Number of Models"
        )

        st.plotly_chart(fig_hist, use_container_width=True)

    st.subheader("Scatter Plot: MMLU - EM vs. GSM8K - EM")

    x_metric = st.selectbox(
        "X-axis metric",
        options=numeric_columns,
        index=numeric_columns.index("MMLU - EM") if "MMLU - EM" in numeric_columns else 0
    )

    y_metric = st.selectbox(
        "Y-axis metric",
        options=numeric_columns,
        index=numeric_columns.index("GSM8K - EM") if "GSM8K - EM" in numeric_columns else min(1, len(numeric_columns) - 1)
    )

    add_trendline = st.checkbox("Add trendline", value=True)

    scatter_df = working_df[["Model", x_metric, y_metric]].dropna()

    if len(scatter_df) < 2:
        st.warning("At least two valid rows are needed for the scatter plot.")
    else:
        correlation = scatter_df[x_metric].corr(scatter_df[y_metric])

        fig_scatter = px.scatter(
            scatter_df,
            x=x_metric,
            y=y_metric,
            hover_name="Model",
            title=f"{x_metric} vs. {y_metric}"
        )

        if add_trendline:
            fig_scatter = add_manual_trendline(
                fig_scatter,
                scatter_df,
                x_metric,
                y_metric
            )

        fig_scatter.update_layout(
            xaxis_title=x_metric,
            yaxis_title=y_metric
        )

        st.plotly_chart(fig_scatter, use_container_width=True)

        st.metric("Pearson correlation", f"{correlation:.4f}")

        st.markdown(f"""
        **Brief interpretation:**  
        The scatter plot compares **{x_metric}** with **{y_metric}**.
        A positive correlation means that models with stronger performance on one
        benchmark tend to have stronger performance on the other benchmark.
        This describes an association in the data, not a causal relationship.
        """)

    st.subheader("Top Models Bar Chart")

    ranking_metric = st.selectbox(
        "Ranking metric",
        options=numeric_columns,
        index=numeric_columns.index("Mean win rate") if "Mean win rate" in numeric_columns else 0
    )

    valid_ranked_df = working_df.dropna(subset=[ranking_metric])

    if len(valid_ranked_df) == 0:
        st.warning("No valid values for the selected ranking metric.")
    else:
        top_n = st.slider(
            "Number of top models",
            min_value=1,
            max_value=min(30, len(valid_ranked_df)),
            value=min(10, len(valid_ranked_df))
        )

        ranked_df = valid_ranked_df.nlargest(top_n, ranking_metric)
        ranked_df = ranked_df.sort_values(ranking_metric)

        fig_bar = px.bar(
            ranked_df,
            x=ranking_metric,
            y="Model",
            orientation="h",
            hover_data=numeric_columns,
            title=f"Top {top_n} Models by {ranking_metric}"
        )

        fig_bar.update_layout(
            xaxis_title=ranking_metric,
            yaxis_title="Model"
        )

        st.plotly_chart(fig_bar, use_container_width=True)


# ============================================================
# Tab 3: Model Comparison
# ============================================================

with tab3:
    st.header("3. Model Comparison")

    st.markdown("""
    This tab is an additional professional feature.  
    It allows comparing selected models across multiple benchmark metrics.
    """)

    model_options = working_df["Model"].dropna().astype(str).tolist()

    selected_models = st.multiselect(
        "Choose models to compare",
        options=model_options,
        default=model_options[:min(8, len(model_options))]
    )

    default_compare_metrics = [
        col for col in ["Mean win rate", "MMLU - EM", "GSM8K - EM"]
        if col in numeric_columns
    ]

    selected_metrics = st.multiselect(
        "Choose metrics to compare",
        options=numeric_columns,
        default=default_compare_metrics
    )

    if len(selected_models) == 0 or len(selected_metrics) == 0:
        st.warning("Choose at least one model and one metric.")
    else:
        comparison_df = working_df[
            working_df["Model"].astype(str).isin(selected_models)
        ][["Model"] + selected_metrics]

        long_df = comparison_df.melt(
            id_vars="Model",
            value_vars=selected_metrics,
            var_name="Benchmark",
            value_name="Score"
        ).dropna()

        fig_compare = px.bar(
            long_df,
            x="Model",
            y="Score",
            color="Benchmark",
            barmode="group",
            title="Selected Model Comparison"
        )

        fig_compare.update_layout(
            xaxis_title="Model",
            yaxis_title="Score"
        )

        st.plotly_chart(fig_compare, use_container_width=True)

        st.dataframe(comparison_df, use_container_width=True)


# ============================================================
# Tab 4: Bootstrap CI
# ============================================================

with tab4:
    st.header("4. Custom Bootstrap Confidence Interval")

    st.markdown("""
    **Lecture connection:** This part is based on Lecture 3.  
    Bootstrap sampling means resampling the observed data with replacement.
    For each bootstrap sample, we compute the statistic of interest.
    Here, the homework asks us to generate 2000 bootstrap samples of the
    **MMLU - EM** data and compute the **median** for each sample.
    """)

    bootstrap_metric = st.selectbox(
        "Bootstrap metric",
        options=numeric_columns,
        index=numeric_columns.index("MMLU - EM") if "MMLU - EM" in numeric_columns else 0
    )

    n_bootstrap = st.slider(
        "Number of bootstrap samples",
        min_value=500,
        max_value=10000,
        value=2000,
        step=500
    )

    confidence_level = st.slider(
        "Confidence level",
        min_value=0.80,
        max_value=0.99,
        value=0.95,
        step=0.01
    )

    bootstrap_seed = st.number_input(
        "Bootstrap random seed",
        min_value=0,
        value=42,
        step=1
    )

    bootstrap_values = working_df[bootstrap_metric].dropna().to_numpy()

    if len(bootstrap_values) == 0:
        st.warning("No valid values for the selected bootstrap metric.")
    else:
        bootstrap_medians = custom_bootstrap_medians(
            values=bootstrap_values,
            n_bootstrap=n_bootstrap,
            seed=int(bootstrap_seed)
        )

        lower_bound, upper_bound = percentile_bootstrap_ci(
            bootstrap_medians,
            confidence_level=confidence_level
        )

        observed_median = np.median(bootstrap_values)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Observed values", len(bootstrap_values))
        c2.metric("Observed median", f"{observed_median:.4f}")
        c3.metric("CI lower", f"{lower_bound:.4f}")
        c4.metric("CI upper", f"{upper_bound:.4f}")

        fig_bootstrap = px.histogram(
            x=bootstrap_medians,
            nbins=30,
            title=f"Bootstrap Distribution of Median {bootstrap_metric}",
            labels={
                "x": "Bootstrap median",
                "y": "Frequency"
            }
        )

        fig_bootstrap.add_vline(
            x=lower_bound,
            line_dash="dash",
            annotation_text=f"Lower = {lower_bound:.3f}"
        )

        fig_bootstrap.add_vline(
            x=upper_bound,
            line_dash="dash",
            annotation_text=f"Upper = {upper_bound:.3f}"
        )

        fig_bootstrap.add_vline(
            x=observed_median,
            line_dash="dot",
            annotation_text=f"Observed = {observed_median:.3f}"
        )

        st.plotly_chart(fig_bootstrap, use_container_width=True)

        bootstrap_results = pd.DataFrame({
            "Statistic": [
                "Observed median",
                "Mean of bootstrap medians",
                "Standard deviation of bootstrap medians",
                f"{int(confidence_level * 100)}% CI lower bound",
                f"{int(confidence_level * 100)}% CI upper bound"
            ],
            "Value": [
                observed_median,
                np.mean(bootstrap_medians),
                np.std(bootstrap_medians, ddof=1),
                lower_bound,
                upper_bound
            ]
        })

        st.dataframe(
            bootstrap_results.style.format({"Value": "{:.4f}"}),
            use_container_width=True
        )

        st.markdown("""
        **Interpretation:**  
        The percentile bootstrap confidence interval is constructed directly
        from the empirical distribution of the bootstrap medians. This is useful
        because benchmark leaderboard data may be skewed or clustered, so the
        bootstrap avoids relying on a strict normality assumption for the median.
        """)


# ============================================================
# Tab 5: Copyable Report
# ============================================================

with tab5:
    st.header("5. Copyable Report Text")

    st.markdown("""
    This text updates according to the current selected subset.
    For the final homework submission, use **All cleaned data** unless the teacher
    specifically asks you to report a subset.
    """)

    report_summary = make_summary_table(
        working_df,
        ["MMLU - EM", "GSM8K - EM"]
    )

    paired_report = working_df[["MMLU - EM", "GSM8K - EM"]].dropna()

    if len(paired_report) >= 2:
        report_corr = paired_report["MMLU - EM"].corr(paired_report["GSM8K - EM"])
    else:
        report_corr = np.nan

    report_mmlu_values = working_df["MMLU - EM"].dropna().to_numpy()

    if len(report_mmlu_values) > 0:
        report_bootstrap_medians = custom_bootstrap_medians(
            report_mmlu_values,
            n_bootstrap=2000,
            seed=42
        )

        report_lower, report_upper = percentile_bootstrap_ci(
            report_bootstrap_medians,
            confidence_level=0.95
        )

        report_observed_median = np.median(report_mmlu_values)
    else:
        report_lower = np.nan
        report_upper = np.nan
        report_observed_median = np.nan

    if not report_summary.empty:
        report_text = f"""
Question 4 -- LLM Benchmark Analysis

This wet exercise is based on Lecture 1 and Lecture 3. The EDA and visualization parts follow Lecture 1, where we learned to load data using Pandas, inspect the structure of the data, clean missing values, convert columns to numeric values, compute summary statistics, and visualize distributions and relationships. The bootstrap part follows Lecture 3, where we learned to resample the observed data with replacement and use the resulting bootstrap statistics to construct confidence intervals.

After loading the dataset, dash values were converted into standard missing values (NaN), and the benchmark columns were converted into numeric columns. After applying the selected filters, the current dataset contains {len(working_df)} models.

For MMLU - EM, the mean is {report_summary.loc["MMLU - EM", "Mean"]:.4f}, the median is {report_summary.loc["MMLU - EM", "Median"]:.4f}, the minimum is {report_summary.loc["MMLU - EM", "Min"]:.4f}, the maximum is {report_summary.loc["MMLU - EM", "Max"]:.4f}, and the standard deviation is {report_summary.loc["MMLU - EM", "Standard deviation"]:.4f}.

For GSM8K - EM, the mean is {report_summary.loc["GSM8K - EM", "Mean"]:.4f}, the median is {report_summary.loc["GSM8K - EM", "Median"]:.4f}, the minimum is {report_summary.loc["GSM8K - EM", "Min"]:.4f}, the maximum is {report_summary.loc["GSM8K - EM", "Max"]:.4f}, and the standard deviation is {report_summary.loc["GSM8K - EM", "Standard deviation"]:.4f}.

The histogram of MMLU - EM shows the distribution of general knowledge benchmark scores across the evaluated models. The scatter plot compares MMLU - EM on the x-axis with GSM8K - EM on the y-axis. The Pearson correlation between the two metrics is {report_corr:.4f}. This suggests the direction and strength of the relationship between general knowledge performance and mathematical reasoning performance. However, this is an observed association and should not be interpreted as a causal relationship.

For the bootstrap analysis, 2000 bootstrap samples were generated from the MMLU - EM scores by sampling with replacement. The median was calculated for each bootstrap sample. The observed median MMLU - EM score is {report_observed_median:.4f}. Using the percentile bootstrap method, the 95% confidence interval for the true median MMLU - EM score is ({report_lower:.4f}, {report_upper:.4f}).

This confidence interval describes the uncertainty around the estimated median MMLU - EM score based on the available benchmark results.
"""
    else:
        report_text = "Report text cannot be generated because the required columns are missing."

    st.text_area(
        "Copy this text into your notebook/report",
        report_text,
        height=500
    )
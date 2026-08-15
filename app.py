import streamlit as st
import pandas as pd
import plotly.express as px
import shap

from google import genai

from sklearn.metrics import (
    confusion_matrix,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)

from modules.models import (
    detect_problem_type,
    prepare_data,
    train_classification_models,
    train_regression_models,
)

from ui import (
    apply_custom_css,
    show_header,
    show_metric_cards,
    show_feature_cards,
    show_how_it_works,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI-Powered Data Analysis Platform",
    page_icon="📊",
    layout="wide",
)


# =========================================================
# UI SETUP
# =========================================================

apply_custom_css()

show_header(
    "AI-Powered Data Analysis Platform",
    "Analyze, visualize, model, and understand your data with AI.",
)


# =========================================================
# SESSION STATE
# =========================================================

if "current_page" not in st.session_state:
    st.session_state["current_page"] = "home"

if "df" not in st.session_state:
    st.session_state["df"] = None


# =========================================================
# GEMINI CLIENT
# =========================================================

try:
    client = genai.Client(
        api_key=st.secrets["GEMINI_API_KEY"]
    )
except Exception:
    client = None


# =========================================================
# NAVIGATION FUNCTIONS
# =========================================================

def go_to_page(page_name):
    """Navigate to a specific application page."""
    st.session_state["current_page"] = page_name
    st.rerun()


def back_to_home():
    """Return to the analysis menu."""
    st.session_state["current_page"] = "home"
    st.rerun()


# =========================================================
# DASHBOARD
# =========================================================

def show_dashboard(df):
    st.subheader("Dashboard")

    show_metric_cards(
        rows=df.shape[0],
        columns=df.shape[1],
        missing=df.isnull().sum().sum(),
        duplicates=df.duplicated().sum(),
    )

    st.markdown("### Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Columns**")
        st.write(list(df.columns))

    with col2:
        st.markdown("**Data Types**")

        data_types = (
            df.dtypes.astype(str)
            .rename("Data Type")
            .to_frame()
        )

        st.dataframe(
            data_types,
            use_container_width=True,
        )


# =========================================================
# DATA QUALITY
# =========================================================

def show_data_quality(df):
    st.subheader("Data Quality")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum()),
        )

    with col2:
        st.metric(
            "Duplicate Rows",
            int(df.duplicated().sum()),
        )

    # -----------------------------------------------------
    # Missing Values
    # -----------------------------------------------------

    st.markdown("### Missing Values")

    missing_values = df.isnull().sum()
    missing_table = missing_values[missing_values > 0]

    if len(missing_table) > 0:
        st.dataframe(
            missing_table.rename("Missing Values"),
            use_container_width=True,
        )
    else:
        st.success("No missing values found.")

    # -----------------------------------------------------
    # Data Types
    # -----------------------------------------------------

    st.markdown("### Data Types")

    data_types = (
        df.dtypes.astype(str)
        .reset_index()
    )

    data_types.columns = [
        "Column",
        "Data Type",
    ]

    st.dataframe(
        data_types,
        use_container_width=True,
        hide_index=True,
    )

    # -----------------------------------------------------
    # Duplicate Rows
    # -----------------------------------------------------

    st.markdown("### Duplicate Rows")

    duplicate_count = df.duplicated().sum()

    st.write(
        f"Duplicate rows found: **{duplicate_count}**"
    )

    if duplicate_count > 0:

        if st.button(
            "Remove Duplicate Rows",
            key="remove_duplicates",
        ):
            st.session_state["df"] = df.drop_duplicates()

            st.success(
                "Duplicate rows removed successfully."
            )

            st.rerun()

    # -----------------------------------------------------
    # Missing Value Handling
    # -----------------------------------------------------

    st.markdown("### Missing Value Handling")

    cleaning_option = st.selectbox(
        "Choose how to handle missing values",
        [
            "Do Nothing",
            "Drop Rows",
            "Fill with Mean",
            "Fill with Median",
            "Fill with Mode",
        ],
        key="cleaning_option",
    )

    if cleaning_option == "Do Nothing":

        st.info("No cleaning applied.")

    elif cleaning_option == "Drop Rows":

        if st.button(
            "Apply Drop Rows",
            key="apply_drop_rows",
        ):
            st.session_state["df"] = df.dropna()

            st.success(
                "Rows with missing values removed."
            )

            st.rerun()

    elif cleaning_option == "Fill with Mean":

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns

        if len(numeric_columns) == 0:

            st.info(
                "No numerical columns available."
            )

        elif st.button(
            "Apply Mean Imputation",
            key="apply_mean",
        ):

            new_df = df.copy()

            new_df[numeric_columns] = (
                new_df[numeric_columns]
                .fillna(
                    new_df[numeric_columns].mean()
                )
            )

            st.session_state["df"] = new_df

            st.success(
                "Numerical missing values filled with mean."
            )

            st.rerun()

    elif cleaning_option == "Fill with Median":

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns

        if len(numeric_columns) == 0:

            st.info(
                "No numerical columns available."
            )

        elif st.button(
            "Apply Median Imputation",
            key="apply_median",
        ):

            new_df = df.copy()

            new_df[numeric_columns] = (
                new_df[numeric_columns]
                .fillna(
                    new_df[numeric_columns].median()
                )
            )

            st.session_state["df"] = new_df

            st.success(
                "Numerical missing values filled with median."
            )

            st.rerun()

    elif cleaning_option == "Fill with Mode":

        categorical_columns = df.select_dtypes(
            include=["object", "category"]
        ).columns

        if len(categorical_columns) == 0:

            st.info(
                "No categorical columns available."
            )

        elif st.button(
            "Apply Mode Imputation",
            key="apply_mode",
        ):

            new_df = df.copy()

            for column in categorical_columns:

                mode = new_df[column].mode()

                if not mode.empty:
                    new_df[column] = (
                        new_df[column]
                        .fillna(mode.iloc[0])
                    )

            st.session_state["df"] = new_df

            st.success(
                "Categorical missing values filled with mode."
            )

            st.rerun()


# =========================================================
# EDA
# =========================================================

def show_eda(df):
    st.subheader("Exploratory Data Analysis")

    # -----------------------------------------------------
    # Statistical Summary
    # -----------------------------------------------------

    st.markdown("### Statistical Summary")

    try:
        st.dataframe(
            df.describe(),
            use_container_width=True,
        )
    except Exception:
        st.info(
            "Statistical summary is not available."
        )

    # -----------------------------------------------------
    # Categorical Summary
    # -----------------------------------------------------

    st.markdown("### Categorical Summary")

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    if len(categorical_columns) > 0:

        selected_category = st.selectbox(
            "Select categorical column",
            categorical_columns,
            key="eda_category",
        )

        value_counts = (
            df[selected_category]
            .value_counts()
            .rename("Count")
            .reset_index()
        )

        value_counts.columns = [
            selected_category,
            "Count",
        ]

        st.dataframe(
            value_counts,
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No categorical columns available."
        )

    # -----------------------------------------------------
    # Correlation
    # -----------------------------------------------------

    st.markdown("### Correlation Matrix")

    numeric_columns = df.select_dtypes(
        include="number"
    )

    if numeric_columns.shape[1] >= 2:

        correlation = numeric_columns.corr()

        st.dataframe(
            correlation,
            use_container_width=True,
        )

    else:

        st.info(
            "At least two numerical columns are required."
        )

    # -----------------------------------------------------
    # Outlier Detection
    # -----------------------------------------------------

    st.markdown("### Outlier Detection")

    numeric_column_list = df.select_dtypes(
        include="number"
    ).columns

    if len(numeric_column_list) > 0:

        selected_column = st.selectbox(
            "Select numerical column",
            numeric_column_list,
            key="outlier_column",
        )

        q1 = df[selected_column].quantile(0.25)
        q3 = df[selected_column].quantile(0.75)

        iqr = q3 - q1

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        outliers = df[
            (df[selected_column] < lower_limit)
            | (df[selected_column] > upper_limit)
        ]

        st.write(
            f"Number of outliers: **{len(outliers)}**"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Lower Limit",
                round(lower_limit, 2),
            )

        with col2:
            st.metric(
                "Upper Limit",
                round(upper_limit, 2),
            )

        if len(outliers) > 0:

            st.write("### Outlier Records")

            st.dataframe(
                outliers,
                use_container_width=True,
            )

        else:

            st.success(
                "No outliers detected in this column."
            )

    else:

        st.info(
            "No numerical columns available."
        )


# =========================================================
# VISUALIZATIONS
# =========================================================

def show_visualizations(df):
    st.subheader("Data Visualizations")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    # -----------------------------------------------------
    # Histogram
    # -----------------------------------------------------

    st.markdown("### 1. Histogram")

    if len(numeric_columns) > 0:

        selected_column = st.selectbox(
            "Select numerical column",
            numeric_columns,
            key="histogram_column",
        )

        fig = px.histogram(
            df,
            x=selected_column,
            title=f"Distribution of {selected_column}",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    else:

        st.info(
            "No numerical columns available."
        )

    # -----------------------------------------------------
    # Bar Chart
    # -----------------------------------------------------

    st.markdown("### 2. Bar Chart")

    if len(categorical_columns) > 0:

        selected_category = st.selectbox(
            "Select categorical column",
            categorical_columns,
            key="bar_column",
        )

        value_counts = (
            df[selected_category]
            .value_counts()
            .reset_index()
        )

        value_counts.columns = [
            selected_category,
            "Count",
        ]

        fig = px.bar(
            value_counts,
            x=selected_category,
            y="Count",
            title=f"Distribution of {selected_category}",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    else:

        st.info(
            "No categorical columns available."
        )

    # -----------------------------------------------------
    # Box Plot
    # -----------------------------------------------------

    st.markdown("### 3. Box Plot")

    if len(numeric_columns) > 0:

        selected_box_column = st.selectbox(
            "Select numerical column",
            numeric_columns,
            key="box_column",
        )

        fig = px.box(
            df,
            y=selected_box_column,
            title=f"Box Plot of {selected_box_column}",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    else:

        st.info(
            "No numerical columns available."
        )

    # -----------------------------------------------------
    # Scatter Plot
    # -----------------------------------------------------

    st.markdown("### 4. Scatter Plot")

    if len(numeric_columns) >= 2:

        col1, col2 = st.columns(2)

        with col1:
            x_column = st.selectbox(
                "X-axis",
                numeric_columns,
                key="scatter_x",
            )

        with col2:
            y_column = st.selectbox(
                "Y-axis",
                numeric_columns,
                key="scatter_y",
            )

        fig = px.scatter(
            df,
            x=x_column,
            y=y_column,
            title=f"{x_column} vs {y_column}",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    else:

        st.info(
            "At least two numerical columns are required."
        )

    # -----------------------------------------------------
    # Line Chart
    # -----------------------------------------------------

    st.markdown("### 5. Line Chart")

    if len(numeric_columns) > 0:

        line_column = st.selectbox(
            "Select numerical column",
            numeric_columns,
            key="line_column",
        )

        fig = px.line(
            df,
            y=line_column,
            title=f"Trend of {line_column}",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    else:

        st.info(
            "No numerical columns available."
        )

    # -----------------------------------------------------
    # Correlation Heatmap
    # -----------------------------------------------------

    st.markdown("### 6. Correlation Heatmap")

    if len(numeric_columns) >= 2:

        correlation = df[
            numeric_columns
        ].corr()

        fig = px.imshow(
            correlation,
            text_auto=True,
            title="Correlation Heatmap",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    else:

        st.info(
            "At least two numerical columns are required."
        )


# =========================================================
# MACHINE LEARNING
# =========================================================

def show_machine_learning(df):
    st.header("Machine Learning")

    st.write(
        "Select a target column that the model should predict."
    )

    if len(df.columns) == 0:
        st.error(
            "The dataset does not contain any columns."
        )
        return

    target_column = st.selectbox(
        "Select Target Column",
        df.columns,
        key="target_column",
    )

    if st.button(
        "Train Machine Learning Models",
        key="train_models",
    ):

        with st.spinner(
            "Training machine learning models..."
        ):

            try:

                # -------------------------------------------------
                # Detect Problem Type
                # -------------------------------------------------

                problem_type = detect_problem_type(
                    df[target_column]
                )

                st.info(
                    f"Detected Problem Type: **{problem_type}**"
                )

                # -------------------------------------------------
                # Prepare Data
                # -------------------------------------------------

                (
                    X_train,
                    X_test,
                    y_train,
                    y_test,
                    preprocessor,
                ) = prepare_data(
                    df,
                    target_column,
                )

                # =================================================
                # CLASSIFICATION
                # =================================================

                if problem_type == "Classification":

                    (
                        results,
                        trained_models,
                        best_model,
                        best_model_name,
                    ) = train_classification_models(
                        X_train,
                        X_test,
                        y_train,
                        y_test,
                        preprocessor,
                    )

                    st.subheader(
                        "Classification Model Comparison"
                    )

                    st.dataframe(
                        results,
                        use_container_width=True,
                    )

                    st.success(
                        f"Best Model: {best_model_name}"
                    )

                    # -------------------------------------------------
                    # Confusion Matrix
                    # -------------------------------------------------

                    st.subheader("Confusion Matrix")

                    predictions = best_model.predict(
                        X_test
                    )

                    cm = confusion_matrix(
                        y_test,
                        predictions,
                    )

                    fig = px.imshow(
                        cm,
                        text_auto=True,
                        title=f"Confusion Matrix - {best_model_name}",
                        labels={
                            "x": "Predicted",
                            "y": "Actual",
                        },
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                    )

                    # -------------------------------------------------
                    # SHAP
                    # -------------------------------------------------

                    show_shap_analysis(
                        best_model,
                        X_test,
                        "classification",
                        target_column,
                    )

                # =================================================
                # REGRESSION
                # =================================================

                else:

                    (
                        results,
                        trained_models,
                        best_model,
                        best_model_name,
                    ) = train_regression_models(
                        X_train,
                        X_test,
                        y_train,
                        y_test,
                        preprocessor,
                    )

                    st.subheader(
                        "Regression Model Comparison"
                    )

                    st.dataframe(
                        results,
                        use_container_width=True,
                    )

                    st.success(
                        f"Best Model: {best_model_name}"
                    )

                    predictions = best_model.predict(
                        X_test
                    )

                    # -------------------------------------------------
                    # Metrics
                    # -------------------------------------------------

                    r2 = r2_score(
                        y_test,
                        predictions,
                    )

                    mae = mean_absolute_error(
                        y_test,
                        predictions,
                    )

                    rmse = (
                        mean_squared_error(
                            y_test,
                            predictions,
                        )
                        ** 0.5
                    )

                    st.subheader(
                        "Regression Evaluation"
                    )

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric(
                            "R² Score",
                            round(r2, 4),
                        )

                    with col2:
                        st.metric(
                            "MAE",
                            round(mae, 4),
                        )

                    with col3:
                        st.metric(
                            "RMSE",
                            round(rmse, 4),
                        )

                    # -------------------------------------------------
                    # Actual vs Predicted
                    # -------------------------------------------------

                    st.markdown(
                        "### Actual vs Predicted"
                    )

                    prediction_df = pd.DataFrame(
                        {
                            "Actual": y_test.values,
                            "Predicted": predictions,
                        }
                    )

                    fig = px.scatter(
                        prediction_df,
                        x="Actual",
                        y="Predicted",
                        title="Actual vs Predicted Values",
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                    )

                    # -------------------------------------------------
                    # Prediction Table
                    # -------------------------------------------------

                    st.markdown(
                        "### Prediction Results"
                    )

                    st.dataframe(
                        prediction_df.head(20),
                        use_container_width=True,
                    )

                    # -------------------------------------------------
                    # SHAP
                    # -------------------------------------------------

                    show_shap_analysis(
                        best_model,
                        X_test,
                        "regression",
                        target_column,
                    )

            except Exception as e:

                st.error(
                    f"Machine Learning Error: "
                    f"{type(e).__name__}: {e}"
                )


# =========================================================
# SHAP ANALYSIS
# =========================================================

def show_shap_analysis(
    best_model,
    X_test,
    problem_type,
    target_column,
):
    st.subheader("Explainable AI - SHAP")

    st.write(
        "SHAP explains which features influence "
        "the model's predictions."
    )

    try:

        # -------------------------------------------------
        # Extract Model
        # -------------------------------------------------

        trained_model = best_model.named_steps["model"]

        preprocessing = (
            best_model.named_steps["preprocessing"]
        )

        # -------------------------------------------------
        # Transform Data
        # -------------------------------------------------

        X_test_transformed = (
            preprocessing.transform(X_test)
        )

        if hasattr(
            X_test_transformed,
            "toarray",
        ):
            X_test_transformed = (
                X_test_transformed.toarray()
            )

        X_test_transformed = (
            X_test_transformed.astype(float)
        )

        # Keep SHAP fast
        X_shap = X_test_transformed[:50]

        # -------------------------------------------------
        # Feature Names
        # -------------------------------------------------

        feature_names = (
            preprocessing
            .get_feature_names_out()
        )

        # -------------------------------------------------
        # Tree Explainer
        # -------------------------------------------------

        explainer = shap.TreeExplainer(
            trained_model
        )

        shap_values = explainer.shap_values(
            X_shap,
            check_additivity=False,
        )

        # -------------------------------------------------
        # Calculate Importance
        # -------------------------------------------------

        if isinstance(shap_values, list):

            importance = sum(
                abs(values).mean(axis=0)
                for values in shap_values
            ) / len(shap_values)

        else:

            if len(shap_values.shape) == 3:

                importance = (
                    abs(shap_values)
                    .mean(axis=(0, 2))
                )

            else:

                importance = (
                    abs(shap_values)
                    .mean(axis=0)
                )

        # -------------------------------------------------
        # SHAP DataFrame
        # -------------------------------------------------

        shap_df = pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance": importance,
            }
        )

        shap_df = (
            shap_df
            .sort_values(
                "Importance",
                ascending=False,
            )
            .head(15)
        )

        # -------------------------------------------------
        # Display
        # -------------------------------------------------

        st.markdown(
            f"### Top Features Influencing {target_column}"
        )

        st.dataframe(
            shap_df,
            use_container_width=True,
            hide_index=True,
        )

        fig = px.bar(
            shap_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="SHAP Feature Importance",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.success(
            "SHAP analysis completed successfully!"
        )

    except Exception as e:

        st.warning(
            f"SHAP analysis could not be completed: "
            f"{type(e).__name__}: {e}"
        )


# =========================================================
# AI BUSINESS INSIGHTS
# =========================================================

def show_ai_insights(df):
    st.header("AI-Generated Business Insights")

    st.write(
        "Gemini analyzes the dataset and generates "
        "business-oriented insights."
    )

    if client is None:

        st.error(
            "Gemini API is not configured. "
            "Please add GEMINI_API_KEY to Streamlit secrets."
        )

        return

    if st.button(
        "Generate AI Business Insights",
        key="generate_ai_insights",
    ):

        with st.spinner(
            "Gemini is analyzing your dataset..."
        ):

            try:

                # -------------------------------------------------
                # Dataset Summary
                # -------------------------------------------------

                numeric_columns = df.select_dtypes(
                    include="number"
                ).columns

                categorical_columns = df.select_dtypes(
                    include=["object", "category"]
                ).columns

                if len(numeric_columns) > 0:

                    numerical_summary = (
                        df[numeric_columns]
                        .describe()
                        .round(2)
                        .to_string()
                    )

                else:

                    numerical_summary = (
                        "No numerical columns available."
                    )

                missing_summary = (
                    df.isnull()
                    .sum()
                    .sort_values(
                        ascending=False
                    )
                )

                missing_summary = (
                    missing_summary[
                        missing_summary > 0
                    ]
                    .to_string()
                )

                if not missing_summary:

                    missing_summary = (
                        "No missing values."
                    )

                dataset_summary = f"""
DATASET INFORMATION

Rows: {df.shape[0]:,}
Columns: {df.shape[1]}

COLUMN NAMES
{list(df.columns)}

DATA TYPES
{df.dtypes.to_string()}

MISSING VALUES
{missing_summary}

DUPLICATE ROWS
{df.duplicated().sum():,}

NUMERICAL STATISTICS
{numerical_summary}

CATEGORICAL COLUMNS
{list(categorical_columns)}
"""

                # -------------------------------------------------
                # Gemini Prompt
                # -------------------------------------------------

                prompt = f"""
You are a professional data analyst.

Analyze the dataset information provided below.

{dataset_summary}

IMPORTANT RULES:

1. Use ONLY the information provided.
2. Do NOT invent facts, statistics, relationships, or trends.
3. Do NOT claim causation unless causal evidence is provided.
4. Clearly distinguish observations from recommendations.
5. Keep the analysis professional and easy to understand.
6. If there is insufficient information, say so.
7. Do not fabricate numerical values.

Provide the response in exactly this structure:

## 1. Key Findings

Give 3 to 5 important observations supported by the dataset.

## 2. Important Patterns

Describe meaningful patterns that can reasonably be identified
from the provided statistics.

## 3. Business Recommendations

Give 3 practical recommendations based only on the available evidence.

## 4. Data Quality

Discuss missing values, duplicate rows, and obvious data-quality
issues shown in the dataset summary.
"""

                # -------------------------------------------------
                # Gemini API
                # -------------------------------------------------

                response = client.interactions.create(
                    model="gemini-3.5-flash",
                    input=prompt,
                )

                # -------------------------------------------------
                # Display
                # -------------------------------------------------

                st.subheader("AI Analysis")

                st.markdown(
                    response.output_text
                )

                st.success(
                    "AI business insights generated successfully!"
                )

            except Exception as e:

                st.error(
                    f"Gemini Error: "
                    f"{type(e).__name__}: {e}"
                )


# =========================================================
# MAIN CSV UPLOADER
# =========================================================

uploaded_file = st.file_uploader(
    "Upload your CSV dataset",
    type=["csv"],
    key="main_csv_uploader",
)


# =========================================================
# NO FILE UPLOADED
# =========================================================

if uploaded_file is None:

    st.session_state["df"] = None
    st.session_state["current_page"] = "home"

    st.markdown(
        "## Upload your CSV dataset"
    )

    show_feature_cards()

    show_how_it_works()

    st.info(
        "Please upload a CSV file to start the analysis."
    )

    st.stop()


# =========================================================
# READ CSV
# =========================================================

try:

    df = pd.read_csv(
        uploaded_file,
        encoding="latin1",
    )

except Exception as e:

    st.error(
        f"Error reading CSV file: "
        f"{type(e).__name__}: {e}"
    )

    st.stop()


# =========================================================
# STORE DATASET
# =========================================================

st.session_state["df"] = df

df = st.session_state["df"]


# =========================================================
# SUCCESS MESSAGE
# =========================================================

st.success(
    f"CSV uploaded successfully: **{uploaded_file.name}**"
)


# =========================================================
# ANALYSIS MENU
# =========================================================

st.markdown("## Choose an Analysis")

col1, col2, col3 = st.columns(3)

with col1:

    if st.button(
        "Data Dashboard",
        use_container_width=True,
    ):
        go_to_page("dashboard")

    if st.button(
        "Data Quality",
        use_container_width=True,
    ):
        go_to_page("data_quality")


with col2:

    if st.button(
        "EDA",
        use_container_width=True,
    ):
        go_to_page("eda")

    if st.button(
        "Data Visualization",
        use_container_width=True,
    ):
        go_to_page("visualization")


with col3:

    if st.button(
        "Machine Learning",
        use_container_width=True,
    ):
        go_to_page("machine_learning")

    if st.button(
        "AI Insights",
        use_container_width=True,
    ):
        go_to_page("ai_insights")


# =========================================================
# CURRENT PAGE
# =========================================================

current_page = st.session_state["current_page"]


# =========================================================
# BACK BUTTON
# =========================================================

if current_page != "home":

    if st.button(
        "← Back to Analysis Menu",
        key="back_to_home",
    ):
        back_to_home()


# =========================================================
# PAGE ROUTING
# =========================================================

if current_page == "home":

    st.subheader("Dataset Overview")

    show_metric_cards(
        rows=df.shape[0],
        columns=df.shape[1],
        missing=df.isnull().sum().sum(),
        duplicates=df.duplicated().sum(),
    )

    st.markdown("### Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True,
        hide_index=True,
    )


elif current_page == "dashboard":

    show_dashboard(df)


elif current_page == "data_quality":

    show_data_quality(df)


elif current_page == "eda":

    show_eda(df)


elif current_page == "visualization":

    show_visualizations(df)


elif current_page == "machine_learning":

    show_machine_learning(df)


elif current_page == "ai_insights":

    show_ai_insights(df)
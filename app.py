import streamlit as st
import pandas as pd
import plotly.express as px
import shap
from google import genai

from sklearn.metrics import (
    confusion_matrix,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from modules.models import (
    detect_problem_type,
    prepare_data,
    train_classification_models,
    train_regression_models
)
client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"]
)


# =========================================================
# PAGE TITLE
# =========================================================

st.title("AI-Powered Automated Data Analysis Platform")

st.write("Upload your CSV dataset.")


# =========================================================
# CSV FILE UPLOAD
# =========================================================

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)


# =========================================================
# MAIN PROGRAM
# =========================================================

if uploaded_file is not None:

    # =====================================================
    # READ CSV
    # =====================================================

    try:

        df = pd.read_csv(
            uploaded_file,
            encoding="latin1"
        )

    except Exception as e:

        st.error(
            f"Error reading CSV file: {type(e).__name__}: {e}"
        )

        st.stop()


    # =====================================================
    # DATASET PREVIEW
    # =====================================================

    st.subheader("Dataset Preview")

    st.dataframe(
        df,
        use_container_width=True
    )


    # =====================================================
    # DATASET INFORMATION
    # =====================================================

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Rows",
            df.shape[0]
        )

    with col2:

        st.metric(
            "Columns",
            df.shape[1]
        )


    # =====================================================
    # DATA QUALITY REPORT
    # =====================================================

    st.subheader("Data Quality Report")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Missing Values",
            df.isnull().sum().sum()
        )

    with col2:

        st.metric(
            "Duplicate Rows",
            df.duplicated().sum()
        )


    # =====================================================
    # DATA TYPES
    # =====================================================

    st.subheader("Data Types")

    data_types = (
        df.dtypes
        .astype(str)
        .reset_index()
        .rename(
            columns={
                "index": "Column",
                0: "Data Type"
            }
        )
    )

    st.dataframe(
        data_types,
        use_container_width=True
    )


    # =====================================================
    # MISSING VALUE HANDLING
    # =====================================================

    st.subheader("Missing Value Handling")

    missing_values = df.isnull().sum()

    missing_table = missing_values[
        missing_values > 0
    ]

    if len(missing_table) > 0:

        st.dataframe(
            missing_table,
            use_container_width=True
        )

    else:

        st.success(
            "No missing values found."
        )


    cleaning_option = st.selectbox(
        "Choose how to handle missing values",
        [
            "Do Nothing",
            "Drop Rows",
            "Fill with Mean",
            "Fill with Median",
            "Fill with Mode"
        ],
        key="cleaning_option"
    )


    # =====================================================
    # APPLY CLEANING
    # =====================================================

    if cleaning_option == "Do Nothing":

        st.write(
            "No cleaning applied."
        )


    elif cleaning_option == "Drop Rows":

        df = df.dropna()

        st.success(
            "Rows with missing values have been dropped."
        )

        st.write(
            f"Remaining rows: {len(df)}"
        )


    elif cleaning_option == "Fill with Mean":

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns

        if len(numeric_columns) > 0:

            df[numeric_columns] = (
                df[numeric_columns]
                .fillna(
                    df[numeric_columns].mean()
                )
            )

            st.success(
                "Missing numerical values filled with column means."
            )

        else:

            st.info(
                "No numerical columns available for mean imputation."
            )


    elif cleaning_option == "Fill with Median":

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns

        if len(numeric_columns) > 0:

            df[numeric_columns] = (
                df[numeric_columns]
                .fillna(
                    df[numeric_columns].median()
                )
            )

            st.success(
                "Missing numerical values filled with column medians."
            )

        else:

            st.info(
                "No numerical columns available for median imputation."
            )


    elif cleaning_option == "Fill with Mode":

        categorical_columns = df.select_dtypes(
            include=["object", "category"]
        ).columns

        if len(categorical_columns) > 0:

            for column in categorical_columns:

                if not df[column].mode().empty:

                    df[column] = (
                        df[column]
                        .fillna(
                            df[column].mode()[0]
                        )
                    )

            st.success(
                "Missing categorical values filled with column modes."
            )

        else:

            st.info(
                "No categorical columns available for mode imputation."
            )


    # =====================================================
    # DUPLICATE ROWS
    # =====================================================

    st.subheader("Duplicate Rows")

    duplicate_count = df.duplicated().sum()

    st.write(
        f"Duplicate rows found: {duplicate_count}"
    )

    if duplicate_count > 0:

        remove_duplicates = st.button(
            "Remove Duplicate Rows",
            key="remove_duplicates"
        )

        if remove_duplicates:

            df = df.drop_duplicates()

            st.success(
                "Duplicate rows removed successfully."
            )

            st.write(
                f"Remaining rows: {len(df)}"
            )


    # =====================================================
    # EXPLORATORY DATA ANALYSIS
    # =====================================================

    st.subheader("Exploratory Data Analysis")


    # =====================================================
    # STATISTICAL SUMMARY
    # =====================================================

    st.write("### Statistical Summary")

    try:

        st.dataframe(
            df.describe(),
            use_container_width=True
        )

    except Exception:

        st.info(
            "Statistical summary is not available."
        )


    # =====================================================
    # CATEGORICAL SUMMARY
    # =====================================================

    st.write("### Categorical Summary")

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    if len(categorical_columns) > 0:

        for column in categorical_columns:

            st.write(
                f"Value Counts for {column}"
            )

            st.dataframe(
                df[column].value_counts(),
                use_container_width=True
            )

    else:

        st.info(
            "No categorical columns available."
        )


    # =====================================================
    # CORRELATION MATRIX
    # =====================================================

    st.write("### Correlation Matrix")

    numeric_columns_df = df.select_dtypes(
        include="number"
    )

    if numeric_columns_df.shape[1] >= 2:

        correlation = numeric_columns_df.corr()

        st.dataframe(
            correlation,
            use_container_width=True
        )

    else:

        st.info(
            "At least two numerical columns are required "
            "for correlation analysis."
        )


    # =====================================================
    # DATA VISUALIZATIONS
    # =====================================================

    st.subheader("Data Visualizations")


    # =====================================================
    # 1. HISTOGRAM
    # =====================================================

    st.write("### 1. Histogram")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    if len(numeric_columns) > 0:

        selected_column = st.selectbox(
            "Select a numerical column for Histogram",
            numeric_columns,
            key="histogram_column"
        )

        fig = px.histogram(
            df,
            x=selected_column,
            title=f"Distribution of {selected_column}"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "No numerical columns available for histogram."
        )


    # =====================================================
    # 2. BAR CHART
    # =====================================================

    st.write("### 2. Bar Chart")

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns

    if len(categorical_columns) > 0:

        selected_category = st.selectbox(
            "Select a categorical column for Bar Chart",
            categorical_columns,
            key="bar_column"
        )

        value_counts = (
            df[selected_category]
            .value_counts()
            .reset_index()
        )

        value_counts.columns = [
            selected_category,
            "Count"
        ]

        fig = px.bar(
            value_counts,
            x=selected_category,
            y="Count",
            title=f"Distribution of {selected_category}"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "No categorical columns available for bar chart."
        )


    # =====================================================
    # 3. BOX PLOT
    # =====================================================

    st.write("### 3. Box Plot")

    if len(numeric_columns) > 0:

        selected_box_column = st.selectbox(
            "Select a numerical column for Box Plot",
            numeric_columns,
            key="box_column"
        )

        fig = px.box(
            df,
            y=selected_box_column,
            title=f"Box Plot of {selected_box_column}"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "No numerical columns available for box plot."
        )


    # =====================================================
    # 4. SCATTER PLOT
    # =====================================================

    st.write("### 4. Scatter Plot")

    if len(numeric_columns) >= 2:

        col1, col2 = st.columns(2)

        with col1:

            x_column = st.selectbox(
                "Select X-axis",
                numeric_columns,
                key="scatter_x"
            )

        with col2:

            y_column = st.selectbox(
                "Select Y-axis",
                numeric_columns,
                key="scatter_y"
            )

        fig = px.scatter(
            df,
            x=x_column,
            y=y_column,
            title=f"{x_column} vs {y_column}"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "At least two numerical columns are required "
            "for scatter plot."
        )


    # =====================================================
    # 5. LINE CHART
    # =====================================================

    st.write("### 5. Line Chart")

    if len(numeric_columns) >= 1:

        line_column = st.selectbox(
            "Select numerical column for Line Chart",
            numeric_columns,
            key="line_column"
        )

        fig = px.line(
            df,
            y=line_column,
            title=f"Trend of {line_column}"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "No numerical columns available for line chart."
        )


    # =====================================================
    # 6. CORRELATION HEATMAP
    # =====================================================

    st.write("### 6. Correlation Heatmap")

    if len(numeric_columns) >= 2:

        correlation = df[
            numeric_columns
        ].corr()

        fig = px.imshow(
            correlation,
            text_auto=True,
            title="Correlation Heatmap"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "At least two numerical columns are required "
            "for correlation heatmap."
        )


    # =====================================================
    # OUTLIER DETECTION
    # =====================================================

    st.subheader("Outlier Detection")

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns

    if len(numeric_columns) > 0:

        selected_outlier_column = st.selectbox(
            "Select a numerical column for Outlier Detection",
            numeric_columns,
            key="outlier_column"
        )

        Q1 = df[
            selected_outlier_column
        ].quantile(0.25)

        Q3 = df[
            selected_outlier_column
        ].quantile(0.75)

        IQR = Q3 - Q1

        lower_limit = Q1 - 1.5 * IQR

        upper_limit = Q3 + 1.5 * IQR

        outliers = df[
            (
                df[selected_outlier_column]
                < lower_limit
            )
            |
            (
                df[selected_outlier_column]
                > upper_limit
            )
        ]

        st.write(
            f"Number of outliers: {len(outliers)}"
        )

        st.write(
            f"Lower Limit: {lower_limit:.2f}"
        )

        st.write(
            f"Upper Limit: {upper_limit:.2f}"
        )

        if len(outliers) > 0:

            st.write(
                "Outlier Records:"
            )

            st.dataframe(
                outliers,
                use_container_width=True
            )

        else:

            st.success(
                "No outliers detected in this column."
            )

    else:

        st.info(
            "No numerical columns available for "
            "outlier detection."
        )


    # =========================================================
    # MACHINE LEARNING
    # =========================================================

    st.header("8. Machine Learning")

    st.write(
        "Select a target column that you want the model to predict."
    )


    # =========================================================
    # TARGET COLUMN
    # =========================================================

    if len(df.columns) == 0:

        st.error(
            "The dataset does not contain any columns."
        )

        st.stop()


    target_column = st.selectbox(
        "Select Target Column",
        df.columns,
        key="target_column"
    )


    # =========================================================
    # TRAIN MODELS
    # =========================================================

    if st.button(
        "Train Machine Learning Models",
        key="train_models"
    ):

        with st.spinner(
            "Training machine learning models..."
        ):

            try:

                # =============================================
                # DETECT PROBLEM TYPE
                # =============================================

                problem_type = detect_problem_type(
                    df[target_column]
                )

                st.write(
                    f"Detected Problem Type: "
                    f"**{problem_type}**"
                )


                # =============================================
                # PREPARE DATA
                # =============================================

                (
                    X_train,
                    X_test,
                    y_train,
                    y_test,
                    preprocessor
                ) = prepare_data(
                    df,
                    target_column
                )


                # =================================================
                # CLASSIFICATION
                # =================================================

                if problem_type == "Classification":

                    (
                        results,
                        trained_models,
                        best_model,
                        best_model_name
                    ) = train_classification_models(
                        X_train,
                        X_test,
                        y_train,
                        y_test,
                        preprocessor
                    )


                    # =============================================
                    # MODEL COMPARISON
                    # =============================================

                    st.subheader(
                        "Classification Model Comparison"
                    )

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    st.success(
                        f"Best Model: {best_model_name}"
                    )


                    # =============================================
                    # CONFUSION MATRIX
                    # =============================================

                    st.subheader(
                        "Confusion Matrix"
                    )

                    predictions = best_model.predict(
                        X_test
                    )

                    cm = confusion_matrix(
                        y_test,
                        predictions
                    )

                    fig = px.imshow(
                        cm,
                        text_auto=True,
                        title=(
                            f"Confusion Matrix - "
                            f"{best_model_name}"
                        ),
                        labels={
                            "x": "Predicted",
                            "y": "Actual"
                        }
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )


                    # =============================================
                    # SHAP - CLASSIFICATION
                    # =============================================

                    st.subheader(
                        "Explainable AI - SHAP"
                    )

                    st.write(
                        "SHAP explains which features influence "
                        "the model's predictions."
                    )

                    try:

                        # Get trained model

                        trained_model = (
                            best_model.named_steps[
                                "model"
                            ]
                        )


                        # Get preprocessing pipeline

                        preprocessing = (
                            best_model.named_steps[
                                "preprocessing"
                            ]
                        )


                        # Transform test data

                        X_test_transformed = (
                            preprocessing.transform(
                                X_test
                            )
                        )


                        # Convert sparse matrix to dense

                        if hasattr(
                            X_test_transformed,
                            "toarray"
                        ):

                            X_test_transformed = (
                                X_test_transformed
                                .toarray()
                            )


                        # Convert to float

                        X_test_transformed = (
                            X_test_transformed
                            .astype(float)
                        )


                        # Use only 50 rows

                        X_shap = (
                            X_test_transformed[:50]
                        )


                        # Create TreeExplainer

                        explainer = shap.TreeExplainer(
                            trained_model,
                            feature_perturbation="interventional"
                        )


                        # Calculate SHAP values

                        shap_values = explainer.shap_values(
                            X_shap,
                            check_additivity=False
                        )


                        # Get feature names

                        feature_names = (
                            preprocessing
                            .get_feature_names_out()
                        )


                        # Handle different SHAP formats

                        if isinstance(
                            shap_values,
                            list
                        ):

                            importance = 0

                            for values in shap_values:

                                importance += (
                                    abs(values)
                                    .mean(axis=0)
                                )

                            importance = (
                                importance
                                / len(shap_values)
                            )

                        else:

                            if len(
                                shap_values.shape
                            ) == 3:

                                importance = (
                                    abs(
                                        shap_values
                                    )
                                    .mean(
                                        axis=(0, 2)
                                    )
                                )

                            else:

                                importance = (
                                    abs(
                                        shap_values
                                    )
                                    .mean(axis=0)
                                )


                        # Create SHAP dataframe

                        shap_df = pd.DataFrame({

                            "Feature":
                                feature_names,

                            "Importance":
                                importance

                        })


                        # Sort

                        shap_df = (
                            shap_df
                            .sort_values(
                                "Importance",
                                ascending=False
                            )
                            .head(15)
                        )


                        # Display

                        st.write(
                            "### Top Features "
                            "Influencing Predictions"
                        )

                        st.dataframe(
                            shap_df,
                            use_container_width=True
                        )


                        # SHAP bar chart

                        fig = px.bar(
                            shap_df,
                            x="Importance",
                            y="Feature",
                            orientation="h",
                            title=(
                                "SHAP Feature Importance"
                            )
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )


                        st.success(
                            "SHAP analysis completed successfully!"
                        )


                    except Exception as e:

                        st.error(
                            f"SHAP Error: "
                            f"{type(e).__name__}: {e}"
                        )


                # =================================================
                # REGRESSION
                # =================================================

                else:

                    (
                        results,
                        trained_models,
                        best_model,
                        best_model_name
                    ) = train_regression_models(
                        X_train,
                        X_test,
                        y_train,
                        y_test,
                        preprocessor
                    )


                    # =============================================
                    # MODEL COMPARISON
                    # =============================================

                    st.subheader(
                        "Regression Model Comparison"
                    )

                    st.dataframe(
                        results,
                        use_container_width=True
                    )

                    st.success(
                        f"Best Model: {best_model_name}"
                    )


                    # =============================================
                    # REGRESSION EVALUATION
                    # =============================================

                    st.subheader(
                        "Regression Evaluation"
                    )


                    # Predictions

                    predictions = (
                        best_model.predict(
                            X_test
                        )
                    )


                    # R2

                    r2 = r2_score(
                        y_test,
                        predictions
                    )


                    # MAE

                    mae = mean_absolute_error(
                        y_test,
                        predictions
                    )


                    # RMSE

                    rmse = (
                        mean_squared_error(
                            y_test,
                            predictions
                        )
                        ** 0.5
                    )


                    # =============================================
                    # DISPLAY METRICS
                    # =============================================

                    col1, col2, col3 = st.columns(3)


                    with col1:

                        st.metric(
                            "R² Score",
                            round(r2, 4)
                        )


                    with col2:

                        st.metric(
                            "MAE",
                            round(mae, 4)
                        )


                    with col3:

                        st.metric(
                            "RMSE",
                            round(rmse, 4)
                        )


                    # =============================================
                    # ACTUAL VS PREDICTED
                    # =============================================

                    st.write(
                        "### Actual vs Predicted"
                    )

                    prediction_df = pd.DataFrame({

                        "Actual":
                            y_test.values,

                        "Predicted":
                            predictions

                    })


                    fig = px.scatter(
                        prediction_df,
                        x="Actual",
                        y="Predicted",
                        title=(
                            "Actual vs Predicted Values"
                        ),
                        labels={
                            "Actual":
                                f"Actual {target_column}",

                            "Predicted":
                                f"Predicted {target_column}"
                        }
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )


                    # =============================================
                    # PREDICTION TABLE
                    # =============================================

                    st.write(
                        "### Prediction Results"
                    )

                    st.dataframe(
                        prediction_df.head(20),
                        use_container_width=True
                    )


                    # =============================================
                    # SHAP - REGRESSION
                    # =============================================

                    st.subheader(
                        "Explainable AI - SHAP"
                    )

                    st.write(
                        "SHAP explains which features influence "
                        "the model's predictions."
                    )


                    try:

                        # -----------------------------------------
                        # GET TRAINED MODEL
                        # -----------------------------------------

                        trained_model = (
                            best_model.named_steps[
                                "model"
                            ]
                        )


                        # -----------------------------------------
                        # GET PREPROCESSING
                        # -----------------------------------------

                        preprocessing = (
                            best_model.named_steps[
                                "preprocessing"
                            ]
                        )


                        # -----------------------------------------
                        # TRANSFORM TEST DATA
                        # -----------------------------------------

                        X_test_transformed = (
                            preprocessing.transform(
                                X_test
                            )
                        )


                        # -----------------------------------------
                        # CONVERT SPARSE TO DENSE
                        # -----------------------------------------

                        if hasattr(
                            X_test_transformed,
                            "toarray"
                        ):

                            X_test_transformed = (
                                X_test_transformed
                                .toarray()
                            )


                        # -----------------------------------------
                        # CONVERT TO FLOAT
                        # -----------------------------------------

                        X_test_transformed = (
                            X_test_transformed
                            .astype(float)
                        )


                        # -----------------------------------------
                        # LIMIT SHAP DATA
                        # -----------------------------------------

                        X_shap = (
                            X_test_transformed[:50]
                        )


                        # -----------------------------------------
                        # FEATURE NAMES
                        # -----------------------------------------

                        feature_names = (
                            preprocessing
                            .get_feature_names_out()
                        )


                        # -----------------------------------------
                        # CREATE TREE EXPLAINER
                        # -----------------------------------------

                        explainer = shap.TreeExplainer(
                            trained_model,
                            feature_perturbation="interventional"
                        )


                        # -----------------------------------------
                        # CALCULATE SHAP VALUES
                        # -----------------------------------------

                        shap_values = explainer.shap_values(
                            X_shap,
                            check_additivity=False
                        )


                        # -----------------------------------------
                        # HANDLE SHAP OUTPUT
                        # -----------------------------------------

                        if isinstance(
                            shap_values,
                            list
                        ):

                            shap_values = (
                                shap_values[0]
                            )


                        if len(
                            shap_values.shape
                        ) == 3:

                            shap_values = (
                                shap_values[
                                    :, :, 0
                                ]
                            )


                        # -----------------------------------------
                        # CALCULATE IMPORTANCE
                        # -----------------------------------------

                        importance = (
                            abs(
                                shap_values
                            )
                            .mean(axis=0)
                        )


                        # -----------------------------------------
                        # CREATE DATAFRAME
                        # -----------------------------------------

                        shap_df = pd.DataFrame({

                            "Feature":
                                feature_names,

                            "Importance":
                                importance

                        })


                        # -----------------------------------------
                        # SORT FEATURES
                        # -----------------------------------------

                        shap_df = (
                            shap_df
                            .sort_values(
                                "Importance",
                                ascending=False
                            )
                            .head(15)
                        )


                        # -----------------------------------------
                        # DISPLAY TABLE
                        # -----------------------------------------

                        st.write(
                            f"### Top Features "
                            f"Influencing {target_column}"
                        )

                        st.dataframe(
                            shap_df,
                            use_container_width=True
                        )


                        # -----------------------------------------
                        # SHAP BAR CHART
                        # -----------------------------------------

                        fig = px.bar(
                            shap_df,
                            x="Importance",
                            y="Feature",
                            orientation="h",
                            title=(
                                "SHAP Feature Importance"
                            )
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )


                        st.success(
                            "SHAP analysis completed successfully!"
                        )


                    except Exception as e:

                        st.error(
                            f"SHAP Error: "
                            f"{type(e).__name__}: {e}"
                        )


            except Exception as e:

                st.error(
                    "Machine Learning Error: "
                    f"{type(e).__name__}: {e}"
                )
    # =========================================================
    # AI-GENERATED BUSINESS INSIGHTS
    # =========================================================

    st.header("AI-Generated Business Insights")

    st.write(
        "Gemini analyzes the dataset and generates business-oriented insights."
    )

    if st.button("Generate AI Business Insights"):

        with st.spinner("Gemini is analyzing your dataset..."):

            try:

                # -------------------------------------------------
                # CREATE CLEAN DATASET SUMMARY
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

                    numerical_summary = "No numerical columns available."

                missing_summary = (
                    df.isnull()
                    .sum()
                    .sort_values(ascending=False)
                )

                missing_summary = missing_summary[
                    missing_summary > 0
                ].to_string()

                if not missing_summary:

                    missing_summary = "No missing values."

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
                # GEMINI PROMPT
                # -------------------------------------------------

                prompt = f"""
            You are a professional data analyst.

            Analyze the dataset information provided below.

            {dataset_summary}

            IMPORTANT RULES:

            1. Use ONLY the information provided in the dataset summary.
            2. Do NOT invent facts, statistics, values, relationships, or trends.
            3. Do NOT change, recalculate, or modify numerical values.
            4. If you mention a number, copy it exactly from the provided statistics.
            5. Do not claim that one variable causes another unless causal evidence
            is explicitly provided.
            6. Clearly distinguish between observations and recommendations.
            7. Keep the analysis professional and easy to understand.
            8. If there is insufficient information to make a claim, say so.

            Provide the response in this exact structure:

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

            Do not fabricate numerical values.
            """

                # -------------------------------------------------
                # CALL GEMINI
                # -------------------------------------------------

                response = client.interactions.create(
                    model="gemini-3.5-flash",
                    input=prompt
                )

                # -------------------------------------------------
                # DISPLAY AI RESPONSE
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
# MESSAGE WHEN NO FILE IS UPLOADED
# =========================================================

else:

    st.info(
        "Please upload a CSV file to start the analysis."
    )
# =========================================================
# MACHINE LEARNING MODULE
# =========================================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression

from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    r2_score,
    mean_squared_error,
    mean_absolute_error
)


# =========================================================
# DETECT PROBLEM TYPE
# =========================================================

def detect_problem_type(y):

    if (
        y.dtype == "object"
        or str(y.dtype) == "category"
        or y.nunique() <= 10
    ):
        return "Classification"

    else:
        return "Regression"


# =========================================================
# PREPARE DATA
# =========================================================

def prepare_data(df, target_column):

    # -----------------------------------------------------
    # TARGET
    # -----------------------------------------------------

    y = df[target_column]

    # -----------------------------------------------------
    # FEATURES
    # -----------------------------------------------------

    X = df.drop(
        columns=[target_column]
    ).copy()

    # -----------------------------------------------------
    # REMOVE COMPLETELY EMPTY COLUMNS
    # -----------------------------------------------------

    X = X.dropna(
        axis=1,
        how="all"
    )

    # -----------------------------------------------------
    # REMOVE ID / IDENTIFIER COLUMNS
    # -----------------------------------------------------

    columns_to_drop = []

    for column in X.columns:

        column_name = column.lower()

        # Common ID columns
        if (
            "id" in column_name
            or "row id" in column_name
            or "postal code" in column_name
        ):
            columns_to_drop.append(column)

    X = X.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    # -----------------------------------------------------
    # REMOVE HIGH-CARDINALITY CATEGORICAL COLUMNS
    # -----------------------------------------------------

    categorical_columns_temp = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns

    high_cardinality_columns = []

    for column in categorical_columns_temp:

        unique_ratio = (
            X[column].nunique(dropna=True)
            / len(X)
        )

        # If more than 50% values are unique,
        # it is probably an identifier-like column.
        if unique_ratio > 0.5:

            high_cardinality_columns.append(
                column
            )

    X = X.drop(
        columns=high_cardinality_columns,
        errors="ignore"
    )

    # -----------------------------------------------------
    # DETECT NUMERICAL COLUMNS
    # -----------------------------------------------------

    numerical_columns = X.select_dtypes(
        include="number"
    ).columns

    # -----------------------------------------------------
    # DETECT CATEGORICAL COLUMNS
    # -----------------------------------------------------

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns

    # -----------------------------------------------------
    # NUMERICAL PREPROCESSING
    # -----------------------------------------------------

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            )
        ]
    )

    # -----------------------------------------------------
    # CATEGORICAL PREPROCESSING
    # -----------------------------------------------------

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    # -----------------------------------------------------
    # COMBINE PREPROCESSING
    # -----------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ]
    )

    # -----------------------------------------------------
    # TRAIN TEST SPLIT
    # -----------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor
    )


# =========================================================
# CLASSIFICATION MODELS
# =========================================================

def train_classification_models(
    X_train,
    X_test,
    y_train,
    y_test,
    preprocessor
):

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
    }

    results = []

    trained_models = {}

    for model_name, model in models.items():

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessing",
                    preprocessor
                ),
                (
                    "model",
                    model
                )
            ]
        )

        # Train
        pipeline.fit(
            X_train,
            y_train
        )

        # Predict
        predictions = pipeline.predict(
            X_test
        )

        # Metrics
        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        results.append({

            "Model": model_name,

            "Accuracy": round(
                accuracy,
                4
            ),

            "Precision": round(
                precision,
                4
            ),

            "Recall": round(
                recall,
                4
            ),

            "F1 Score": round(
                f1,
                4
            )
        })

        trained_models[
            model_name
        ] = pipeline

    results_df = pd.DataFrame(
        results
    )

    # Best model
    best_model_name = results_df.loc[
        results_df["F1 Score"].idxmax(),
        "Model"
    ]

    best_model = trained_models[
        best_model_name
    ]

    return (
        results_df,
        trained_models,
        best_model,
        best_model_name
    )


# =========================================================
# REGRESSION MODELS
# =========================================================

def train_regression_models(
    X_train,
    X_test,
    y_train,
    y_test,
    preprocessor
):

    models = {

        "Linear Regression":
            LinearRegression(),

        "Decision Tree":
            DecisionTreeRegressor(
                random_state=42
            ),

        "Random Forest":
            RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
    }

    results = []

    trained_models = {}

    for model_name, model in models.items():

        pipeline = Pipeline(
            steps=[
                (
                    "preprocessing",
                    preprocessor
                ),
                (
                    "model",
                    model
                )
            ]
        )

        # Train model
        pipeline.fit(
            X_train,
            y_train
        )

        # Predictions
        predictions = pipeline.predict(
            X_test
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

        # MSE
        mse = mean_squared_error(
            y_test,
            predictions
        )

        # RMSE
        rmse = mse ** 0.5

        results.append({

            "Model": model_name,

            "R² Score": round(
                r2,
                4
            ),

            "MAE": round(
                mae,
                4
            ),

            "RMSE": round(
                rmse,
                4
            )
        })

        trained_models[
            model_name
        ] = pipeline

    results_df = pd.DataFrame(
        results
    )

    # Best model based on R²
    best_model_name = results_df.loc[
        results_df["R² Score"].idxmax(),
        "Model"
    ]

    best_model = trained_models[
        best_model_name
    ]

    return (
        results_df,
        trained_models,
        best_model,
        best_model_name
    )
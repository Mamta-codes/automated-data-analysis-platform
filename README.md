# AI-Powered Automated Data Analysis Platform

An interactive Streamlit application that automates the data analysis workflow. Users can upload a CSV dataset and perform data inspection, data-quality analysis, outlier detection, machine learning, model evaluation, Explainable AI using SHAP, and AI-generated business insights using Google Gemini.

**Live Demo:** https://automated-data-analysis-platform-y3rufmv9uyf2vqbr9gggkr.streamlit.app/  
**GitHub Repository:** https://github.com/Mamta-codes/automated-data-analysis-platform

---

## Table of Contents

* [Project Overview](#project-overview)
* [Problem Statement](#problem-statement)
* [Key Features](#key-features)
* [Technology Stack](#technology-stack)
* [Project Architecture](#project-architecture)
* [Machine Learning Workflow](#machine-learning-workflow)
* [Machine Learning Models](#machine-learning-models)
* [Explainable AI](#explainable-ai)
* [AI-Generated Business Insights](#ai-generated-business-insights)
* [Installation](#installation)
* [API Key Configuration](#api-key-configuration)
* [Running the Application](#running-the-application)
* [Deployment](#deployment)
* [Security](#security)
* [Limitations](#limitations)
* [Future Improvements](#future-improvements)
* [Learning Outcomes](#learning-outcomes)
* [Author](#author)

---

## Project Overview

Traditional data analysis requires several manual steps, including:

* Loading and understanding the dataset
* Checking data quality
* Handling missing values
* Detecting outliers
* Preparing data for machine learning
* Training multiple models
* Evaluating model performance
* Understanding model predictions
* Generating business insights

This project brings these tasks together into a **single automated data analysis platform**.

The user uploads a CSV dataset, selects a target column for machine learning, and receives analysis and insights through an interactive Streamlit dashboard.

---

## Problem Statement

Data analysts and beginners often spend significant time performing repetitive data-analysis and machine-learning tasks.

The goal of this project is to build a platform that can automatically:

1. Analyze an uploaded dataset.
2. Identify data-quality issues.
3. Detect numerical outliers.
4. Prepare data for machine learning.
5. Detect whether a problem is classification or regression.
6. Train multiple machine-learning models.
7. Compare model performance.
8. Explain model predictions using SHAP.
9. Generate business-oriented insights using Generative AI.

---

## Key Features

### 1. CSV Dataset Upload

Users can upload a CSV dataset directly through the Streamlit interface.

The application automatically loads the dataset and begins the analysis workflow.

### 2. Dataset Preview

The application displays the uploaded dataset in an interactive table.

It also provides basic information such as:

* Number of rows
* Number of columns
* Data types
* Missing values
* Duplicate records

### 3. Data Quality Analysis

The application identifies common data-quality issues, including:

* Missing values
* Duplicate rows
* Empty columns
* Numerical and categorical columns
* Potential identifier columns

### 4. Outlier Detection

The application detects outliers in numerical columns using the **Interquartile Range (IQR)** method.

The following information is displayed:

* Q1
* Q3
* IQR
* Lower limit
* Upper limit
* Number of outliers
* Outlier records

### 5. Automated Machine Learning

The user selects a target column and the application automatically determines whether the problem is:

* Classification
* Regression

The application then trains multiple models and compares their performance.

### 6. Automated Preprocessing

The machine-learning pipeline automatically handles:

* Missing numerical values using median imputation
* Missing categorical values using most-frequent imputation
* Categorical variables using One-Hot Encoding
* Identifier-like columns
* High-cardinality categorical columns

Scikit-learn pipelines are used to combine preprocessing and model training.

### 7. Model Evaluation

Different evaluation metrics are used depending on the problem type.

#### Classification

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix

#### Regression

* R² Score
* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)

The best classification model is selected using **F1 Score**, while the best regression model is selected using **R² Score**.

### 8. Explainable AI

The application uses **SHAP (SHapley Additive exPlanations)** to explain machine-learning predictions.

It identifies the features that have the greatest influence on model predictions and displays them through:

* Feature-importance tables
* SHAP feature-importance charts

This helps users understand model behavior instead of treating the model as a black box.

### 9. AI-Generated Business Insights

The application integrates **Google Gemini** to generate business-oriented insights from the analyzed dataset.

The generated analysis includes:

* Key findings
* Important patterns
* Business recommendations
* Data-quality observations

The Gemini prompt instructs the model to use only the provided dataset summary and avoid fabricating unsupported statistics or relationships.

---

## Technology Stack

| Technology        | Purpose                                   |
| ----------------- | ----------------------------------------- |
| Python            | Core programming language                 |
| Streamlit         | Web application and interactive dashboard |
| Pandas            | Data loading and data analysis            |
| Plotly            | Interactive visualizations                |
| Scikit-learn      | Data preprocessing and machine learning   |
| SHAP              | Explainable AI                            |
| Google Gemini API | AI-generated business insights            |
| Git               | Version control                           |
| GitHub            | Source code management and hosting        |

---

## Project Architecture

```text
AI-Powered Automated Data Analysis Platform
│
├── app.py
│   └── Main Streamlit application
│
├── modules/
│   └── models.py
│       ├── Problem type detection
│       ├── Data preparation
│       ├── Classification models
│       └── Regression models
│
├── requirements.txt
│   └── Project dependencies
│
├── README.md
│   └── Project documentation
│
├── .gitignore
│   └── Prevents secrets and unnecessary files from being committed
│
└── .streamlit/
    └── secrets.toml
        └── Local API credentials
```

> `.streamlit/secrets.toml` is stored locally and is **not uploaded to GitHub**.

---

## Machine Learning Workflow

```text
Upload CSV Dataset
        ↓
Dataset Preview
        ↓
Dataset Information
        ↓
Data Quality Analysis
        ↓
Outlier Detection
        ↓
Select Target Column
        ↓
Detect Problem Type
        ↓
Data Preprocessing
        ↓
Train Multiple Models
        ↓
Evaluate Models
        ↓
Select Best Model
        ↓
Explain Predictions using SHAP
        ↓
Generate AI Business Insights
```

---

## Machine Learning Models

### Classification

The following classification algorithms are implemented:

#### Logistic Regression

A linear classification algorithm used to predict categorical outcomes.

#### Decision Tree Classifier

A tree-based algorithm that makes predictions using a sequence of decision rules.

#### Random Forest Classifier

An ensemble method that combines multiple decision trees to improve predictive performance.

### Regression

The following regression algorithms are implemented:

#### Linear Regression

A statistical and machine-learning method used to predict continuous numerical values.

#### Decision Tree Regressor

A tree-based regression algorithm that predicts continuous values using decision rules.

#### Random Forest Regressor

An ensemble regression algorithm that combines predictions from multiple decision trees.

---

## Explainable AI

The project uses **SHAP (SHapley Additive exPlanations)** to explain the contribution of individual features to model predictions.

The application:

1. Extracts the trained model.
2. Applies the preprocessing pipeline.
3. Calculates SHAP values.
4. Calculates average feature importance.
5. Ranks the most influential features.
6. Displays the results using a table and interactive chart.

This improves model transparency and helps users understand which features influence predictions.

---

## AI-Generated Business Insights

Google Gemini is used to transform dataset-level statistics into understandable business insights.

The application provides the model with information such as:

* Dataset dimensions
* Column names
* Data types
* Missing values
* Duplicate records
* Numerical statistics
* Categorical columns

Gemini then generates:

### Key Findings

Important observations supported by the available dataset information.

### Important Patterns

Meaningful patterns identified from the provided statistics.

### Business Recommendations

Practical recommendations based on the available evidence.

### Data Quality

Observations about missing values, duplicates, and other visible data-quality issues.

The application explicitly instructs the AI not to invent unsupported numerical values or causal relationships.

---

## Installation

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd PROJECT-3
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## API Key Configuration

The application uses the Google Gemini API for AI-generated business insights.

**Never hardcode your API key inside the source code.**

For local development, create:

```text
.streamlit/secrets.toml
```

Add:

```toml
GEMINI_API_KEY = "your_api_key_here"
```

The application accesses the key using Streamlit secrets:

```python
client = genai.Client(
    api_key=st.secrets["GEMINI_API_KEY"]
)
```

The `secrets.toml` file is excluded from Git using `.gitignore`.

---

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

Upload a CSV dataset and select a target column to explore the machine-learning functionality.

---

## Deployment

The application can be deployed using **Streamlit Community Cloud**.

### Deployment Steps

1. Push the project to GitHub.
2. Connect the GitHub repository to Streamlit Community Cloud.
3. Select `app.py` as the main application file.
4. Add the required dependencies from `requirements.txt`.
5. Add the Gemini API key to the deployment's Secrets configuration.
6. Deploy the application.
7. Test the deployed application using a sample CSV dataset.

### Deployment Secret

Add the following secret in Streamlit Cloud:

```toml
GEMINI_API_KEY = "your_api_key_here"
```

The API key should never be included directly in the GitHub repository.

---

## Security

Sensitive credentials are excluded from version control.

The `.gitignore` file prevents files such as:

```text
.streamlit/secrets.toml
.env
.venv/
venv/
__pycache__/
*.pyc
```

from being committed to GitHub.

This keeps API credentials and unnecessary generated files outside the public repository.

---

## Limitations

* Currently supports CSV datasets.
* Automatic classification/regression detection is based on the target column's data type and number of unique values.
* Some datasets may require domain-specific preprocessing.
* High-cardinality categorical features are automatically removed from the machine-learning feature set.
* SHAP explanations may vary depending on the selected model and dataset.
* AI-generated insights depend on the quality and information available in the dataset summary.

---

## Future Improvements

Planned or possible improvements include:

* Excel dataset support
* Automatic visualization recommendations
* Additional machine-learning algorithms
* Hyperparameter tuning
* Cross-validation
* Feature selection
* Automated downloadable reports
* PDF and HTML report generation
* Advanced SHAP visualizations
* Interactive prediction interface
* Automated dataset profiling
* Additional Generative AI models
* Model persistence and prediction APIs

---

## Learning Outcomes

This project provided practical experience with:

* Python
* Pandas
* Data preprocessing
* Exploratory data analysis
* Data visualization
* Machine learning
* Scikit-learn pipelines
* Model evaluation
* Explainable AI
* SHAP
* Generative AI
* Google Gemini API integration
* Streamlit
* Git and GitHub
* Application deployment

---

## Author

**Mamta Patil**

Data Science and AI Project

This project demonstrates an end-to-end approach to automated data analysis by combining **Data Science, Machine Learning, Explainable AI, Generative AI, and Streamlit application development**.

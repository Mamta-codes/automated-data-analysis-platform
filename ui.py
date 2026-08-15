import streamlit as st
from textwrap import dedent


# =========================================================
# CUSTOM CSS
# =========================================================

def apply_custom_css():
    """Apply the main styling for the application."""

    st.markdown(
        dedent("""
        <style>

        /* =====================================================
           GLOBAL APP
        ===================================================== */

        .stApp {
            background-color: #0B1120;
            color: #F8FAFC;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .block-container {
            max-width: 1200px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }


        /* =====================================================
           HIDE STREAMLIT DEFAULT ELEMENTS
        ===================================================== */

        #MainMenu {
            visibility: hidden;
        }

        footer {
            visibility: hidden;
        }

        header {
            background-color: transparent !important;
        }


        /* =====================================================
           TYPOGRAPHY
        ===================================================== */

        h1,
        h2,
        h3 {
            color: #FFFFFF !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em;
        }


        /* =====================================================
           HERO
        ===================================================== */

        .hero-title {
            font-size: 2.75rem;
            font-weight: 700;
            background: linear-gradient(
                to right,
                #ffffff,
                #94a3b8
            );
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }

        .hero-subtitle {
            font-size: 1.1rem;
            color: #94A3B8;
            margin-bottom: 2.5rem;
            font-weight: 400;
        }


        /* =====================================================
           SIDEBAR
        ===================================================== */

        [data-testid="stSidebar"] {
            background: rgba(15, 23, 42, 0.85);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border-right: 1px solid rgba(255, 255, 255, 0.05);
        }


        /* =====================================================
           FILE UPLOADER
        ===================================================== */

        [data-testid="stFileUploader"] {
            padding: 2rem;
            border: 1px dashed rgba(255, 255, 255, 0.15);
            border-radius: 12px;
            background: rgba(30, 41, 59, 0.3);
        }


        /* =====================================================
           BUTTONS
        ===================================================== */

        .stButton > button {
            border-radius: 10px;
            border: 1px solid rgba(255, 255, 255, 0.10);
            background-color: #1E293B;
            color: #F8FAFC;
            font-weight: 500;
            min-height: 42px;
        }

        .stButton > button:hover {
            border-color: rgba(56, 189, 248, 0.5);
            color: #FFFFFF;
        }


        /* =====================================================
           METRIC CONTAINERS
        ===================================================== */

        div[data-testid="stMetric"] {
            background: rgba(30, 41, 59, 0.5);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 20px;
        }

        div[data-testid="stMetricLabel"] {
            color: #94A3B8 !important;
        }

        div[data-testid="stMetricValue"] {
            color: #FFFFFF !important;
        }


        /* =====================================================
           DATAFRAME
        ===================================================== */

        [data-testid="stDataFrame"] {
            border-radius: 10px;
        }

        </style>
        """),
        unsafe_allow_html=True
    )


# =========================================================
# SIDEBAR
# =========================================================

def show_sidebar():
    """Renders the sidebar navigation."""

    with st.sidebar:

        st.markdown(
            """
            <div style="padding-bottom: 2rem;">

                <div style="
                    font-size: 1.5rem;
                    font-weight: 700;
                    color: #FFFFFF;
                ">
                    Nexus Analytics
                </div>

                <div style="
                    font-size: 0.85rem;
                    color: #94A3B8;
                ">
                    AI Data Engine
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )

        pages = [
            "Dashboard",
            "Data Preview",
            "Data Cleaning",
            "EDA",
            "Visualizations",
            "Machine Learning",
            "Explainable AI",
            "AI Insights"
        ]

        return st.radio(
            "Navigation",
            pages,
            label_visibility="collapsed"
        )


# =========================================================
# HEADER
# =========================================================

def show_header(
    title="AI-Powered Data Analysis Platform",
    subtitle="Analyze, visualize, model, and understand your data with AI."
):
    """Renders the application header."""

    st.markdown(
        f"""
        <div class="hero-title">
            {title}
        </div>

        <div class="hero-subtitle">
            {subtitle}
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# SECTION HEADER
# =========================================================

def show_section_header(title):
    """Renders a section header."""

    st.markdown(
        f"""
        <h3 style="
            margin-top: 2rem;
            margin-bottom: 1rem;
            color: #E2E8F0;
            font-size: 1.25rem;
        ">
            {title}
        </h3>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# FEATURE CARDS
# =========================================================

def show_feature_cards():
    """
    Intentionally left empty.

    The application should show ONLY the upload section
    before a CSV file is uploaded.
    """

    return


# =========================================================
# METRIC CARDS
# =========================================================

def show_metric_cards(
    rows,
    columns,
    missing=None,
    duplicates=0,
    missing_values=None
):
    """
    Displays dataset metrics using native Streamlit
    components instead of HTML.
    """

    # Support both parameter names
    if missing_values is not None:
        missing = missing_values

    if missing is None:
        missing = 0

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Rows",
            value=f"{rows:,}"
        )

    with col2:
        st.metric(
            label="Columns",
            value=f"{columns:,}"
        )

    with col3:
        st.metric(
            label="Missing Values",
            value=f"{missing:,}"
        )

    with col4:
        st.metric(
            label="Duplicates",
            value=f"{duplicates:,}"
        )


# =========================================================
# INSIGHT CARD
# =========================================================

def show_insight_card(
    insight_type,
    content
):
    """Displays an AI insight."""

    st.markdown(
        f"""
        <div style="
            background: rgba(14, 165, 233, 0.05);
            border-left: 4px solid #0EA5E9;
            border-radius: 0 8px 8px 0;
            padding: 16px 20px;
            margin-bottom: 12px;
        ">

            <div style="
                font-size: 0.75rem;
                font-weight: 700;
                color: #0EA5E9;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                margin-bottom: 4px;
            ">
                {insight_type}
            </div>

            <div style="
                font-size: 0.95rem;
                color: #E2E8F0;
            ">
                {content}
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# HOW IT WORKS
# =========================================================

def show_how_it_works():
    """
    Intentionally left empty.

    The application should not show the How It Works
    section before uploading a dataset.
    """

    return
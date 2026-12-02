
# ==============================================
# STUDENT PERFORMANCE PREDICTION
# End-to-End Data Science Project
# ==============================================

# Import required libraries
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path


# ==============================================
# 1. PAGE CONFIGURATION
# ==============================================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)


# ==============================================
# 2. DEFINE PROJECT PATHS
# ==============================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "student_cleaned.csv"

MODEL_DIR = BASE_DIR / "models"


# ==============================================
# 3. LOAD DATASET AND MODELS
# ==============================================

# Cache dataset to avoid repeated loading
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


# Cache trained machine learning models
@st.cache_resource
def load_models():

    model_a = joblib.load(
        MODEL_DIR / "student_model_with_grades.pkl"
    )

    model_b = joblib.load(
        MODEL_DIR / "student_model_without_grades.pkl"
    )

    return model_a, model_b


# Load model evaluation results
@st.cache_data
def load_results():

    cv_results = pd.read_csv(
        MODEL_DIR / "cv_results.csv"
    )

    test_results = pd.read_csv(
        MODEL_DIR / "test_results.csv"
    )

    return cv_results, test_results


# Load all required resources
try:
    df = load_data()
    model_a, model_b = load_models()
    cv_results, test_results = load_results()

except FileNotFoundError:

    st.error(
        "Required files are missing. "
        "Complete data cleaning and model training first."
    )

    st.code("python src/train_model.py")

    st.stop()


# ==============================================
# 4. SIDEBAR NAVIGATION
# ==============================================

st.sidebar.title("🎓 Student Analytics")

st.sidebar.caption(
    "Data Science & Machine Learning"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Data Analysis",
        "Grade Prediction",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Educational Machine Learning Project"
)

st.sidebar.caption(
    "Built using Python and Streamlit"
)


# ==============================================
# 5. PROJECT OVERVIEW
# ==============================================

if page == "Project Overview":

    st.title("🎓 Student Performance Prediction")

    st.subheader(
        "End-to-End Data Science & Machine Learning"
    )

    st.write(
        """
        This project analyzes educational data and
        predicts final mathematics grades using
        supervised machine learning algorithms.

        The project compares predictions with and
        without previous academic grades.
        """
    )

    st.divider()

    # Display dataset statistics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Students",
        len(df)
    )

    col2.metric(
        "Dataset Columns",
        df.shape[1]
    )

    col3.metric(
        "Average Final Grade",
        f"{df['G3'].mean():.2f}/20"
    )

    col4.metric(
        "Passing Rate",
        f"{(df['G3'] >= 10).mean() * 100:.2f}%"
    )

    st.divider()

    st.subheader("Project Workflow")

    st.markdown(
        """
        1. Data Collection
        2. Data Cleaning and Validation
        3. Exploratory Data Analysis
        4. Feature Engineering
        5. Machine Learning Model Training
        6. Model Evaluation
        7. Streamlit Deployment
        """
    )

    st.subheader("Technologies Used")

    st.write(
        "Python | Pandas | NumPy | Matplotlib | "
        "Seaborn | Scikit-learn | Joblib | Streamlit"
    )

    st.subheader("Dataset Preview")

    # Show selected academic columns
    st.dataframe(
        df[
            [
                "studytime",
                "failures",
                "absences",
                "G1",
                "G2",
                "G3"
            ]
        ].head(10)
    )

    st.markdown(
        "[Dataset Source - UCI Machine Learning Repository]"
        "(https://archive.ics.uci.edu/dataset/320/student+performance)"
    )


# ==============================================
# 6. DATA ANALYSIS
# ==============================================

elif page == "Data Analysis":

    st.title("📊 Exploratory Data Analysis")

    st.write(
        "Explore relationships between academic "
        "features and final student grades."
    )

    chart = st.selectbox(
        "Select an analysis",
        [
            "Final Grade Distribution",
            "Study Time vs Final Grade",
            "Absences vs Final Grade",
            "Previous Failures vs Final Grade",
            "Previous Grades vs Final Grade",
            "Correlation Heatmap",
            "Pass and Fail Distribution"
        ]
    )

    # Create matplotlib figure
    fig, ax = plt.subplots(figsize=(9, 5))

    sns.set_theme(style="whitegrid")

    # Final grade distribution
    if chart == "Final Grade Distribution":

        sns.histplot(
            data=df,
            x="G3",
            discrete=True,
            color="steelblue",
            ax=ax
        )

        ax.set_xlabel("Final Grade")
        ax.set_ylabel("Number of Students")

    # Study time analysis
    elif chart == "Study Time vs Final Grade":

        sns.barplot(
            data=df,
            x="studytime",
            y="G3",
            color="steelblue",
            ax=ax
        )

        ax.set_xlabel("Study Time Category")
        ax.set_ylabel("Average Final Grade")

    # Absence analysis
    elif chart == "Absences vs Final Grade":

        sns.scatterplot(
            data=df,
            x="absences",
            y="G3",
            alpha=0.7,
            ax=ax
        )

        ax.set_xlabel("School Absences")
        ax.set_ylabel("Final Grade")

    # Previous academic failures
    elif chart == "Previous Failures vs Final Grade":

        sns.barplot(
            data=df,
            x="failures",
            y="G3",
            color="steelblue",
            ax=ax
        )

        ax.set_xlabel("Previous Failures")
        ax.set_ylabel("Average Final Grade")

    # Relationship between previous and final grades
    elif chart == "Previous Grades vs Final Grade":

        sns.regplot(
            data=df,
            x="G2",
            y="G3",
            ax=ax
        )

        ax.set_xlabel("Second Period Grade")
        ax.set_ylabel("Final Grade")

    # Correlation analysis
    elif chart == "Correlation Heatmap":

        columns = [
            "studytime",
            "failures",
            "absences",
            "G1",
            "G2",
            "G3"
        ]

        sns.heatmap(
            df[columns].corr(),
            annot=True,
            cmap="coolwarm",
            fmt=".2f",
            center=0,
            ax=ax
        )

    # Pass and fail analysis
    elif chart == "Pass and Fail Distribution":

        passed = (df["G3"] >= 10).sum()
        failed = (df["G3"] < 10).sum()

        ax.pie(
            [passed, failed],
            labels=["Pass", "Fail"],
            autopct="%1.1f%%",
            colors=["seagreen", "salmon"],
            startangle=90
        )

    # Display selected visualization
    ax.set_title(chart)

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.caption(
        "Correlation does not imply causation."
    )

    st.divider()

    st.subheader("Descriptive Statistics")

    st.dataframe(
        df[
            [
                "studytime",
                "failures",
                "absences",
                "G1",
                "G2",
                "G3"
            ]
        ].describe().round(2)
    )


# ==============================================
# 7. GRADE PREDICTION
# ==============================================

elif page == "Grade Prediction":

    st.title("🎯 Student Grade Prediction")

    st.write(
        "Enter fictional student information "
        "to demonstrate the trained model."
    )

    # Select prediction approach
    approach = st.radio(
        "Prediction Approach",
        [
            "With Previous Grades",
            "Without Previous Grades"
        ]
    )

    study_options = {
        "Less than 2 hours": 1,
        "2 - 5 hours": 2,
        "5 - 10 hours": 3,
        "More than 10 hours": 4
    }

    # Create input form
    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            studytime = st.selectbox(
                "Weekly Study Time",
                list(study_options.keys())
            )

            failures = st.number_input(
                "Previous Academic Failures",
                min_value=0,
                max_value=3,
                value=0,
                step=1
            )

            absences = st.number_input(
                "Number of Absences",
                min_value=0,
                max_value=int(df["absences"].max()),
                value=0,
                step=1
            )

        with col2:

            schoolsup = st.selectbox(
                "Extra School Support",
                ["yes", "no"]
            )

            famsup = st.selectbox(
                "Family Educational Support",
                ["yes", "no"]
            )

            internet = st.selectbox(
                "Internet Access",
                ["yes", "no"]
            )

        # Display grade inputs only when required
        if approach == "With Previous Grades":

            grade_col1, grade_col2 = st.columns(2)

            with grade_col1:

                g1 = st.slider(
                    "First Period Grade (G1)",
                    min_value=0,
                    max_value=20,
                    value=12
                )

            with grade_col2:

                g2 = st.slider(
                    "Second Period Grade (G2)",
                    min_value=0,
                    max_value=20,
                    value=14
                )

        # Submit prediction form
        submitted = st.form_submit_button(
            "Predict Final Grade"
        )

    # Execute prediction
    if submitted:

        # Create input dictionary
        student_data = {
            "studytime": [study_options[studytime]],
            "failures": [failures],
            "absences": [absences],
            "schoolsup": [schoolsup],
            "famsup": [famsup],
            "internet": [internet]
        }

        # Select appropriate machine learning model
        if approach == "With Previous Grades":

            student_data["G1"] = [g1]
            student_data["G2"] = [g2]

            selected_model = model_a

        else:

            selected_model = model_b

        # Convert input into a pandas DataFrame
        input_df = pd.DataFrame(student_data)

        # Predict final grade
        prediction = float(
            selected_model.predict(input_df)[0]
        )

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            "Estimated Final Grade",
            f"{prediction:.2f} / 20"
        )

        # Check whether prediction is within grade range
        if 0 <= prediction <= 20:

            st.progress(prediction / 20)

        else:

            st.warning(
                "The model returned a value outside "
                "the valid grading range."
            )

        st.caption(
            "This is a statistical estimate, "
            "not a guaranteed academic outcome."
        )

        with st.expander("View Input Features"):

            st.dataframe(input_df)

    st.info(
        "For educational demonstration only. "
        "Do not use these predictions for real "
        "academic decisions about students."
    )


# ==============================================
# 8. MODEL PERFORMANCE
# ==============================================

elif page == "Model Performance":

    st.title("📈 Machine Learning Model Performance")

    st.write(
        "Compare regression algorithms using "
        "cross-validation and held-out testing data."
    )

    st.subheader("Final Testing Results")

    # Display actual evaluation metrics
    st.dataframe(
        test_results.round(4)
    )

    # Display best model for each approach
    for _, row in test_results.iterrows():

        st.subheader(row["Approach"])

        st.write(
            f"Selected Algorithm: **{row['Model']}**"
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "MAE",
            f"{row['MAE']:.4f}"
        )

        col2.metric(
            "MSE",
            f"{row['MSE']:.4f}"
        )

        col3.metric(
            "RMSE",
            f"{row['RMSE']:.4f}"
        )

        col4.metric(
            "R² Score",
            f"{row['R2']:.4f}"
        )

    st.divider()

    st.subheader("Cross-Validation Results")

    st.dataframe(
        cv_results.round(4)
    )

    # Select metric for model comparison
    metric = st.selectbox(
        "Select Evaluation Metric",
        ["RMSE", "MAE", "MSE", "R2"]
    )

    # Create model comparison chart
    fig, ax = plt.subplots(figsize=(10, 5))

    sns.barplot(
        data=cv_results,
        x="Model",
        y=metric,
        hue="Approach",
        ax=ax
    )

    ax.set_title(f"Model Comparison - {metric}")

    ax.tick_params(
        axis="x",
        rotation=15
    )

    fig.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    st.markdown(
        """
        **Evaluation Metrics**

        - MAE: Mean Absolute Error
        - MSE: Mean Squared Error
        - RMSE: Root Mean Squared Error
        - R²: Coefficient of Determination

        Lower error values and higher R² scores
        generally indicate better performance.

        R² is not classification accuracy.
        """
    )


# ==============================================
# 9. APPLICATION FOOTER
# ==============================================

st.divider()

st.caption(
    "Student Performance Prediction | "
    "Data Science Portfolio Project | "
    "Built with Python, Scikit-learn and Streamlit"
)

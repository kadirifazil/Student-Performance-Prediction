## Exploratory Data Analysis - Key Insights

1. The dataset contains 395 student records.
2. The average final grade is approximately 10.42 out of 20.
3. Previous academic grades (G1 and G2) show strong
   positive correlations with final grades.
4. Previous academic failures show a negative
   correlation with final grades.
5. Study time shows a weak positive linear correlation
   with academic performance.
6. Absences show a weak linear correlation with final grades.
7. Approximately 67% of students achieved a passing grade.
8. Correlation alone does not establish causation.



# Student Performance Prediction

## Project Overview

An end-to-end Data Science and Machine Learning project
designed to analyze student academic performance and
predict final mathematics grades using supervised
regression algorithms.

The project compares model performance with and without
previous academic grades to understand their contribution
to prediction performance.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook
- Git and GitHub

## Dataset

UCI Student Performance Dataset (Mathematics)

- Student records: 395
- Dataset columns: 33
- Target variable: G3 (Final Grade)
- Grade range: 0-20
- Machine learning task: Regression

Source:
https://archive.ics.uci.edu/dataset/320/student-performance

Dataset credit: Paulo Cortez, Student Performance (2014),
UCI Machine Learning Repository.

Dataset license: CC BY 4.0.
https://creativecommons.org/licenses/by/4.0/

A cleaned version of the original dataset is included
for reproducible analysis and model training.

## Project Workflow

1. Data Collection
2. Data Cleaning and Validation
3. Exploratory Data Analysis
4. Feature Selection and Engineering
5. Categorical Encoding
6. Train-Test Split
7. Machine Learning Model Training
8. Cross-Validation and Model Selection
9. Model Evaluation and Serialization
10. Streamlit Application Development

## Machine Learning Algorithms

- Dummy Regressor (Baseline)
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

## Model Evaluation

Models were compared using 5-fold cross-validation
on training data and evaluated on held-out test data.

Evaluation metrics:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R2 Score

Actual evaluation results are available in:

- models/cv_results.csv
- models/test_results.csv

## Prediction Approaches

### Approach A: With Previous Grades

Uses eight academic and educational features,
including G1 and G2.

### Approach B: Without Previous Grades

Uses six academic and educational features,
excluding G1 and G2.

## Application Features

- Project overview and dataset statistics
- Exploratory data analysis visualizations
- Interactive student grade prediction
- Two prediction approaches
- Machine learning model comparison
- Model evaluation dashboard

## Project Structure

```text
Student-Performance-Prediction/
├── data/
├── notebooks/
├── models/
├── src/
│   └── train_model.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Usage

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd Student-Performance-Prediction
```

Create a virtual environment:

```bash
py -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Train machine learning models:

```bash
python src/train_model.py
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

## Limitations

- The dataset represents a limited student population.
- Prediction performance depends on available features.
- Correlation does not imply causation.
- Features must be available at the time of prediction.
- Results have not been externally validated.
- The application is for educational demonstration,
  not real academic decision-making.


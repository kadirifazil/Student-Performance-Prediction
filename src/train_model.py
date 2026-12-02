
# Import required libraries
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.base import clone

from sklearn.model_selection import (
    train_test_split,
    cross_validate,
    KFold
)

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "student_cleaned.csv"
MODEL_DIR = BASE_DIR / "models"


# Create reusable preprocessing function
def create_preprocessor(include_grades=True):

    num_features = [
        "studytime",
        "failures",
        "absences"
    ]

    if include_grades:
        num_features += ["G1", "G2"]

    cat_features = [
        "schoolsup",
        "famsup",
        "internet"
    ]

    return ColumnTransformer([
        ("num", "passthrough", num_features),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first"
            ),
            cat_features
        )
    ])


# Main model training function
def train_models():

    # Load cleaned dataset
    df = pd.read_csv(DATA_PATH)

    # Create independent and dependent variables
    features = [
        "studytime", "failures", "absences",
        "G1", "G2",
        "schoolsup", "famsup", "internet"
    ]

    X = df[features]
    y = df["G3"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Initialize machine learning models
    models = {
        "Dummy Regressor": DummyRegressor(
            strategy="mean"
        ),
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=5,
            random_state=42
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            random_state=42
        )
    }

    # Configure cross-validation
    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "MAE": "neg_mean_absolute_error",
        "MSE": "neg_mean_squared_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    }

    # Create models directory
    MODEL_DIR.mkdir(exist_ok=True)

    cv_results = []
    test_results = []

    # Train both prediction approaches
    for include_grades in [True, False]:

        if include_grades:
            train_data = X_train.copy()
            test_data = X_test.copy()
            approach = "With Grades"
            filename = "student_model_with_grades.pkl"

        else:
            train_data = X_train.drop(
                columns=["G1", "G2"]
            )
            test_data = X_test.drop(
                columns=["G1", "G2"]
            )
            approach = "Without Grades"
            filename = "student_model_without_grades.pkl"

        best_rmse = float("inf")
        best_name = None

        # Compare all models using cross-validation
        for name, model in models.items():

            pipeline = Pipeline([
                ("preprocessor",
                 create_preprocessor(include_grades)),
                ("model", clone(model))
            ])

            scores = cross_validate(
                pipeline,
                train_data,
                y_train,
                cv=cv,
                scoring=scoring
            )

            rmse = -scores["test_RMSE"].mean()

            cv_results.append({
                "Approach": approach,
                "Model": name,
                "MAE": -scores["test_MAE"].mean(),
                "MSE": -scores["test_MSE"].mean(),
                "RMSE": rmse,
                "R2": scores["test_R2"].mean()
            })

            # Select model with lowest CV RMSE
            if rmse < best_rmse:
                best_rmse = rmse
                best_name = name

        # Create the final selected model
        final_model = Pipeline([
            ("preprocessor",
             create_preprocessor(include_grades)),
            ("model", clone(models[best_name]))
        ])

        # Train the final model
        final_model.fit(train_data, y_train)

        # Make predictions
        predictions = final_model.predict(test_data)

        # Evaluate testing performance
        mae = mean_absolute_error(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, predictions)

        test_results.append({
            "Approach": approach,
            "Model": best_name,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2
        })

        # Save the complete trained pipeline
        joblib.dump(
            final_model,
            MODEL_DIR / filename
        )

        print(f"\nApproach: {approach}")
        print(f"Best Model: {best_name}")
        print(f"MAE: {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2 Score: {r2:.4f}")
        print(f"Model Saved: {filename}")

    # Save evaluation results
    pd.DataFrame(cv_results).sort_values(
        "RMSE"
    ).to_csv(
        MODEL_DIR / "cv_results.csv",
        index=False
    )

    pd.DataFrame(test_results).to_csv(
        MODEL_DIR / "test_results.csv",
        index=False
    )

    print("\nModel training completed successfully!")


# Execute only when running this file directly
if __name__ == "__main__":
    train_models()

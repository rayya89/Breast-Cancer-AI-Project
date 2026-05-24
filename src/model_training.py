from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import joblib


class ModelTrainer:

    def train_logistic_regression(self, X_train, y_train):
        """
        Trains a Logistic Regression model.
        """

        model = LogisticRegression(random_state=42)

        model.fit(X_train, y_train)

        print("Logistic Regression model trained successfully.")

        return model
    
    def train_random_forest(self, X_train, y_train):
        """
        Trains a Random Forest Classifier model.
        """

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

        model.fit(X_train, y_train)

        print("Random Forest model trained successfully.")

        return model


    def predict(self, model, X_test):
        """
        Makes predictions using the trained model.
        """

        predictions = model.predict(X_test)

        return predictions


    def save_model(self, model, file_path):
        """
        Saves the trained model to a file.
        """

        joblib.dump(model, file_path)

        print(f"Model saved successfully at: {file_path}")

    def tune_random_forest(self, X_train, y_train):
        """
        Performs hyperparameter tuning for Random Forest
        using GridSearchCV.
        """
        # Define parameter combinations to test
        param_grid = {"n_estimators": [50, 100, 200],"max_depth": [None, 5, 10] }
        
        # Create base Random Forest model
        rf = RandomForestClassifier(random_state=42)
        
        # Create GridSearchCV
        grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=1)

        # Train all parameter combinations
        grid_search.fit(X_train, y_train)

        print("Best Parameters:", grid_search.best_params_)
        print("Best Cross-Validation Score:", grid_search.best_score_)

        return grid_search.best_estimator_


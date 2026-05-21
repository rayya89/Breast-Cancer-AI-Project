from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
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
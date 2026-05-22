import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)


class ModelEvaluator:

    def evaluate_accuracy(self, y_test, y_pred):
        """
        Calculates accuracy score.
        """

        return accuracy_score(y_test, y_pred)


    def plot_confusion_matrix(self, y_test, y_pred, title="Confusion Matrix"):
        """
        Plots confusion matrix.
        """

        cm = confusion_matrix(y_test, y_pred)

        sns.heatmap(cm, annot=True, fmt='d')
        plt.title(title)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.show()


    def print_classification_report(self, y_test, y_pred):
        """
        Prints precision, recall, and F1-score.
        """

        print(classification_report(y_test, y_pred))


    def plot_roc_curve(self, model, X_test, y_test):
        """
        Plots ROC curve and calculates AUC score.
        """

        y_prob = model.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, y_prob)

        roc_auc = auc(fpr, tpr)

        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
        plt.plot([0, 1], [0, 1], '--')

        plt.title("ROC Curve")
        plt.legend()
        plt.show()

        return roc_auc
    
    def plot_feature_importance(self, model, feature_names, title="Feature Importance"):
        """
        Visualizes feature importance for tree-based machine learning models.
        Helps interpret which features contribute most to model predictions.
        """
        # Extract feature importance values from the trained model
        importance = model.feature_importances_

        # Create a pandas Series to associate feature names with their importance scores
        feature_importance = pd.Series(importance, index=feature_names)

        # Sort feature importance values in ascending order for better visualization
        feature_importance = feature_importance.sort_values(ascending=True)

        plt.figure(figsize=(10, 6))
        feature_importance.plot(kind='barh')
        plt.title(title)
        plt.xlabel("Importance Score")
        plt.show()

    
    def plot_logistic_regression_coefficients(self, model, feature_names, title="Logistic Regression Coefficients"):
        """
        Plots feature importance using coefficients from Logistic Regression.
        """
        importance = model.coef_[0]
        feature_importance = pd.Series(importance, index=feature_names)
        feature_importance = feature_importance.sort_values(ascending=True)
        plt.figure(figsize=(10, 6))
        feature_importance.plot(kind='barh')
        plt.title(title)
        plt.xlabel("Coefficient Value (Impact on Prediction)")
        plt.show()


    def compare_feature_importance(self, rf_model, log_model, feature_names):
        """
        Compares feature importance between Random Forest and Logistic Regression.
        """

        rf_importance = rf_model.feature_importances_
        lr_importance = log_model.coef_[0]

        df_compare = pd.DataFrame({"Feature": feature_names,"Random Forest": rf_importance,"Logistic Regression": lr_importance})

        df_compare.set_index("Feature", inplace=True)

        df_compare.plot(kind='bar', figsize=(12,6))

        plt.title("Feature Importance Comparison")
        plt.ylabel("Importance / Coefficient Value")
        plt.show()
    
    
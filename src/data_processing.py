import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class DataProcessor:

    def load_data(self, file_path):
        """
        Loads the dataset from a CSV file.
        """
        df = pd.read_csv(file_path)
        print("Dataset loaded successfully.")
        print(f"Dataset contains {df.shape[0]} rows and {df.shape[1]} columns.")

        return df
    
    def clean_data(self, df):
        """
        Cleans the dataset by:
        - Removing unnecessary columns
        - Checking duplicates
        - Checking missing values
        """

        # Remove unnecessary columns
        df = df.drop(columns=['id', 'Unnamed: 32'], errors='ignore')

        # Check duplicates
        duplicates = df.duplicated().sum()
        print(f"Number of duplicate rows: {duplicates}")

        # Check missing values
        missing_values = df.isnull().sum().sum()
        print(f"Number of missing values: {missing_values}")

        return df
    
    def encode_target(self, df):
        """
        Encoding diagnosis column as: M -> 1, B -> 0
        """
        df['diagnosis'] = df['diagnosis'].map({'M':1, 'B':0})
        return df
    
    def split_features_target(self, df, target_column='diagnosis'):
        """
        Splits the dataset into features -perdictors- (X) and target (y)
        """
        X = df.drop(columns=[target_column])
        y = df[target_column]
        print("Features and data split completed.")
        return X, y
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """
        Split the dataset into training and testing sets
        """
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
        print("Data split completed.")
        print(f"X_train shape: {X_train.shape}")
        print(f"X_test shape: {X_test.shape}")
        return X_train, X_test, y_train, y_test
    
    def scale_data(self, X_train, X_test):
        """
        Applies standard scaling to features.
        """
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        print("Feature scaling completed.")
        return X_train_scaled, X_test_scaled, scaler
    
    def save_feature_metadata(self, X):
        # Save feature names
        joblib.dump(list(X.columns),"../models/feature_names.pkl")

        # Save feature ranges for Streamlit sliders
        feature_ranges = { feature: { "min": X[feature].min(), "max": X[feature].max(), "mean": X[feature].mean(), "median": X[feature].median()}
        for feature in X.columns }
        joblib.dump(feature_ranges,"../models/feature_ranges.pkl")

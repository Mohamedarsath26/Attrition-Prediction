import pandas as pd
import numpy as np
import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder

class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.ohe = None
        self.categorical_cols = ["BusinessTravel", "Department", "EducationField", "Gender", 
                                 "JobRole", "MaritalStatus", "OverTime"]
        self.skewed_cols = ["DailyRate", "HourlyRate", "MonthlyRate", "PercentSalaryHike"]

    def fit(self, X, y=None):
        # Handle OneHotEncoder compatibility
        try:
            self.ohe = OneHotEncoder(drop="first", sparse_output=False)  # sklearn >= 1.2
        except TypeError:
            self.ohe = OneHotEncoder(drop="first", sparse=False)  # older sklearn
        self.ohe.fit(X[self.categorical_cols])
        return self

    def transform(self, X):
        df = X.copy()

        # Feature Engineering
        df["Experience_Stability"] = df.apply(lambda x: x["YearsAtCompany"] / x["TotalWorkingYears"] 
                                              if x["TotalWorkingYears"] > 0 else 0, axis=1)
        df["Role_Tenure_Ratio"] = df.apply(lambda x: x["YearsInCurrentRole"] / x["YearsAtCompany"] 
                                           if x["YearsAtCompany"] > 0 else 0, axis=1)
        df["Promotion_Frequency"] = df.apply(lambda x: x["YearsSinceLastPromotion"] / x["TotalWorkingYears"] 
                                             if x["TotalWorkingYears"] > 0 else 0, axis=1)
        df["Overwork_Level"] = df.apply(lambda x: x["JobInvolvement"] * (1 if x["OverTime"] == "Yes" else 0), axis=1)
        df["Reward_Fairness"] = df["PerformanceRating"] * df["PercentSalaryHike"]

        # Encode categorical variables
        cat_encoded = self.ohe.transform(df[self.categorical_cols])
        cat_encoded_df = pd.DataFrame(cat_encoded, 
                                      columns=self.ohe.get_feature_names_out(self.categorical_cols),
                                      index=df.index)
        df = pd.concat([df.drop(columns=self.categorical_cols), cat_encoded_df], axis=1)

        # Log transform skewed features
        for col in self.skewed_cols:
            if df[col].min() > 0:
                df[col] = np.log1p(df[col])

        return df
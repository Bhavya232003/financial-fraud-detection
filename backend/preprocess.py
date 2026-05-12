"""
preprocess.py — Feature engineering and preprocessing for the Fraud Detection System.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler


class FraudPreprocessor:
    CATEGORICAL_COLS = {
        "Transaction_Type": "le_transaction_type",
        "Device_Type":      "le_device_type",
        "Location":         "le_location",
    }
    DROP_COLS = ["Transaction_ID", "User_ID"]
    DATE_COL = "Date"
    TARGET = "Fraud_Label"
    AMOUNT_COL = "Amount"

    def __init__(self):
        self.le_transaction_type = LabelEncoder()
        self.le_device_type      = LabelEncoder()
        self.le_location         = LabelEncoder()
        self.scaler = StandardScaler()
        self.feature_columns = []

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.drop(columns=[c for c in self.DROP_COLS if c in df.columns], inplace=True)

        if self.AMOUNT_COL in df.columns:
            df[self.AMOUNT_COL] = np.log1p(df[self.AMOUNT_COL])

        if self.DATE_COL in df.columns:
            parsed = pd.to_datetime(df[self.DATE_COL], dayfirst=True, format="mixed", errors="coerce")
            df["hour"]        = parsed.dt.hour.fillna(0).astype(int)
            df["day_of_week"] = parsed.dt.dayofweek.fillna(0).astype(int)
            df.drop(columns=[self.DATE_COL], inplace=True)

        return df

    def fit(self, df: pd.DataFrame):
        """Fit encoders and scaler on training data only."""
        df = self._prepare(df)

        for col, attr in self.CATEGORICAL_COLS.items():
            if col in df.columns:
                getattr(self, attr).fit(df[col].astype(str))
                df[col] = getattr(self, attr).transform(df[col].astype(str))

        X_df = df.drop(columns=[self.TARGET], errors="ignore")
        numeric_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
        self.scaler.fit(X_df[numeric_cols])
        self.feature_columns = list(X_df.columns)

    def transform_df(self, df: pd.DataFrame):
        """Transform a DataFrame with already-fitted encoders/scaler. Returns (X, y)."""
        df = self._prepare(df)

        for col, attr in self.CATEGORICAL_COLS.items():
            if col in df.columns:
                enc = getattr(self, attr)
                df[col] = df[col].astype(str).map(
                    lambda v, e=enc: int(e.transform([v])[0]) if v in e.classes_ else 0
                )

        y = df[self.TARGET].values if self.TARGET in df.columns else None
        X_df = df.drop(columns=[self.TARGET], errors="ignore")
        numeric_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
        X_df[numeric_cols] = self.scaler.transform(X_df[numeric_cols])
        return X_df.values, y

    def fit_transform(self, df: pd.DataFrame):
        """Fit on df then transform it. Returns (X, y)."""
        self.fit(df)
        return self.transform_df(df)

    def transform(self, data_dict: dict) -> np.ndarray:
        """Transform a single transaction dict for inference."""
        d = data_dict.copy()

        row_data = {
            "Transaction_Type": d.get("Transaction_Type", "PAYMENT"),
            "Device_Type":      d.get("Device_Type", "Mobile"),
            "Location":         d.get("Location", "New York"),
            "Amount":           np.log1p(float(d.get("Amount", 0.0))),
            "Old_Balance_Orig": float(d.get("Old_Balance_Orig", 0.0)),
            "New_Balance_Orig": float(d.get("New_Balance_Orig", 0.0)),
            "Old_Balance_Dest": float(d.get("Old_Balance_Dest", 0.0)),
            "New_Balance_Dest": float(d.get("New_Balance_Dest", 0.0)),
        }

        ts_raw = d.get("Timestamp", d.get("Date", None))
        if ts_raw:
            ts = pd.to_datetime(ts_raw, dayfirst=True, errors="coerce")
            row_data["hour"]        = int(ts.hour)      if ts is not pd.NaT else 0
            row_data["day_of_week"] = int(ts.dayofweek) if ts is not pd.NaT else 0
        else:
            row_data["hour"] = 0
            row_data["day_of_week"] = 0

        for col, attr in self.CATEGORICAL_COLS.items():
            enc = getattr(self, attr)
            val = str(row_data.get(col, ""))
            try:
                row_data[col] = int(enc.transform([val])[0])
            except (ValueError, KeyError):
                row_data[col] = 0

        row = np.array(
            [float(row_data.get(c, 0.0)) for c in self.feature_columns],
            dtype=float,
        ).reshape(1, -1)

        return self.scaler.transform(row)

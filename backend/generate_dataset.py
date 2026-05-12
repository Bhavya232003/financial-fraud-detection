import os
import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_synthetic_data(num_samples=500000, fraud_ratio=0.08):
    random.seed(42)
    np.random.seed(42)

    num_fraud = int(num_samples * fraud_ratio)
    num_normal = num_samples - num_fraud

    device_types = ["Mobile", "Laptop", "Tablet", "Desktop"]
    locations = ["New York", "London", "Sydney", "Tokyo", "Paris", "Berlin", "Toronto", "Dubai"]
    transaction_types = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT", "CASH_IN"]

    start_date = datetime(2023, 1, 1)
    data = []

    def generate_transaction(is_fraud):
        user_id = f"USER_{random.randint(1, 50000)}"
        device = random.choice(device_types)
        location = random.choice(locations)
        date_val = start_date + timedelta(days=random.randint(0, 730), hours=random.randint(0, 23))

        if is_fraud:
            # Fraud types: still weighted toward TRANSFER/CASH_OUT but not exclusive
            t_type = np.random.choice(
                ["TRANSFER", "CASH_OUT", "PAYMENT", "DEBIT"],
                p=[0.50, 0.30, 0.12, 0.08]
            )

            # Amounts overlap with normal — not always large
            amount = round(float(np.random.lognormal(mean=6.0, sigma=2.0)), 2)
            if amount < 20: amount = 20.0

            # Balance patterns: three types — full drain, partial drain, normal-looking
            r = random.random()
            if r < 0.30:
                # Full drain (account emptied)
                oldbalanceOrg = round(amount + random.uniform(0, 50), 2)
                newbalanceOrig = 0.0
            elif r < 0.65:
                # Partial drain
                oldbalanceOrg = round(amount + random.uniform(0, amount * 0.8), 2)
                newbalanceOrig = round(max(0, oldbalanceOrg - amount + random.uniform(-20, 20)), 2)
            else:
                # Looks normal but fraudulent
                oldbalanceOrg = round(amount + float(np.random.lognormal(mean=5.0, sigma=1.2)), 2)
                newbalanceOrig = round(oldbalanceOrg - amount, 2)

            oldbalanceDest = round(float(np.random.lognormal(mean=5.0, sigma=1.5)), 2)
            if t_type == "TRANSFER":
                newbalanceDest = round(oldbalanceDest + amount, 2)
            elif t_type == "CASH_OUT":
                newbalanceDest = round(max(0, oldbalanceDest - amount * random.uniform(0.7, 1.0)), 2)
            else:
                newbalanceDest = round(oldbalanceDest + amount * random.uniform(0.5, 1.0), 2)

            # Late-night: weaker signal — 35% chance
            if random.random() < 0.35:
                date_val = start_date + timedelta(days=random.randint(0, 730), hours=random.randint(0, 4))

        else:
            t_type = np.random.choice(transaction_types, p=[0.40, 0.10, 0.30, 0.05, 0.15])

            amount = round(float(np.random.lognormal(mean=4.5, sigma=1.8)), 2)
            if amount < 1.0: amount = 1.0

            oldbalanceOrg = round(amount + float(np.random.lognormal(mean=5.5, sigma=1.2)), 2)

            if t_type in ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"]:
                newbalanceOrig = round(max(0, oldbalanceOrg - amount + random.gauss(0, 5)), 2)
            else:
                newbalanceOrig = round(oldbalanceOrg + amount, 2)

            oldbalanceDest = round(float(np.random.lognormal(mean=6.0, sigma=1.5)), 2)
            if t_type in ["PAYMENT", "TRANSFER", "CASH_IN", "DEBIT"]:
                newbalanceDest = round(oldbalanceDest + amount, 2)
            else:
                newbalanceDest = round(max(0, oldbalanceDest - amount), 2)

            # Occasional late-night normal transactions (noise)
            if random.random() < 0.08:
                date_val = start_date + timedelta(days=random.randint(0, 730), hours=random.randint(0, 4))

        return {
            "Transaction_ID": "",
            "User_ID": user_id,
            "Date": date_val.strftime("%d %B %Y %H:%M"),
            "Transaction_Type": t_type,
            "Amount": amount,
            "Old_Balance_Orig": oldbalanceOrg,
            "New_Balance_Orig": newbalanceOrig,
            "Old_Balance_Dest": oldbalanceDest,
            "New_Balance_Dest": newbalanceDest,
            "Device_Type": device,
            "Location": location,
            "Fraud_Label": 1 if is_fraud else 0
        }

    for _ in range(num_normal):
        data.append(generate_transaction(is_fraud=False))

    for _ in range(num_fraud):
        data.append(generate_transaction(is_fraud=True))

    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df['Transaction_ID'] = [f"TXN_{i}" for i in range(len(df))]

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(os.path.join(project_root, "data"), exist_ok=True)
    out_path = os.path.join(project_root, "data", "paysim_synthetic_fraud_dataset.csv")
    df.to_csv(out_path, index=False)

    print(f"Generated {num_samples:,} rows.")
    print(f"Actual fraud ratio: {df['Fraud_Label'].mean():.2%}")
    print(f"Saved to {out_path}")

if __name__ == "__main__":
    generate_synthetic_data(num_samples=500000, fraud_ratio=0.08)

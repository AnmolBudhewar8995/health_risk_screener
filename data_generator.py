import numpy as np
import pandas as pd

def generate_data(n=5000, seed=42):
    np.random.seed(seed)

    age = np.random.randint(18, 80, n)
    bmi = np.random.normal(25, 4, n).clip(15, 45)
    systolic_bp = np.random.normal(120, 15, n).clip(90, 200)
    diastolic_bp = np.random.normal(80, 10, n).clip(50, 120)
    cholesterol = np.random.normal(190, 35, n).clip(120, 350)
    glucose = np.random.normal(95, 20, n).clip(60, 300)
    heart_rate = np.random.normal(72, 10, n).clip(40, 130)
    physical_activity = np.random.randint(0, 7, n)  # days/week
    smoking = np.random.binomial(1, 0.25, n)

    # Risk score logic (synthetic)
    risk = (
        (age > 50).astype(int) +
        (bmi > 30).astype(int) +
        (systolic_bp > 140).astype(int) +
        (cholesterol > 240).astype(int) +
        (glucose > 125).astype(int) +
        (smoking == 1).astype(int) -
        (physical_activity >= 4).astype(int)
    )

    # Convert to class labels
    risk_level = np.where(risk <= 1, 0, np.where(risk <= 3, 1, 2))

    df = pd.DataFrame({
        "age": age,
        "bmi": bmi,
        "systolic_bp": systolic_bp,
        "diastolic_bp": diastolic_bp,
        "cholesterol": cholesterol,
        "glucose": glucose,
        "heart_rate": heart_rate,
        "physical_activity": physical_activity,
        "smoking": smoking,
        "risk_level": risk_level
    })

    df.to_csv("synthetic_health.csv", index=False)
    print("Dataset created: synthetic_health.csv")

if __name__ == "__main__":
    generate_data()

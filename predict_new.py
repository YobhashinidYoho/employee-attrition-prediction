"""Predict attrition for new employees.
Usage (from the week2_day5 folder) :
python predict_new.py data/new_employees.csv
"""

import sys
from pathlib import Path
import joblib
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "notebooks"))

in_file = sys.argv[1] if len(sys.argv) > 1 else BASE / "data" / "new_employees.csv"

saved = joblib.load(BASE / "models" / "attrition_model.joblib")
model, threshold = saved["pipeline"], saved["threshold"]

new_data = pd.read_csv(in_file)
proba = model.predict_proba(new_data)[:, 1]

result = pd.DataFrame({"attrition_probability" : proba.round(3), "prediction" : (proba >= threshold).astype(int)})
if "EmployeeNumber" in new_data.columns:
    result.insert(0, "EmployeeNumber", new_data["EmployeeNumber"])

result.to_csv(BASE / "predictions.csv", index = False)
print("Predicted :", len(result), "employees, ", result["prediction"].sum(), "flagged as likely to leave")
print("Saved : predictions.csv")
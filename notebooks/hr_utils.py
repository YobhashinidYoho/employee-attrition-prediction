import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

DROP_COLS = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]

def add_features(d):
    d = d.copy()
    d["tenure_group"] = pd.cut(d["YearsAtCompany"], bins = [-1, 2, 5, 10, 100],
                               labels = ["0-2 yrs", "3-5 yrs", "6-10 yrs", "10+ yrs"]).astype(str)
    d["income_per_exp_year"] = d["MonthlyIncome"] / (d["TotalWorkingYears"] + 1)
    d["promo_gap_ratio"] = d["YearsSinceLastPromotion"] / (d["YearsAtCompany"] + 1)
    d["years_per_company"] = d["TotalWorkingYears"] / (d["NumCompaniesWorked"] + 1)
    d["avg_satisfaction"] = d[["EnvironmentSatisfaction", "JobSatisfaction", "RelationshipSatisfaction", "WorkLifeBalance"]].mean(axis = 1)
    return d

def drop_useless(d):
    return d.drop(columns = DROP_COLS)

def make_pipe(model, X):
    """Features -> drop columns -> impute/scale/one-hot -> model."""
    X_new = drop_useless(add_features(X))
    num_cols = X_new.select_dtypes(include = "number").columns.tolist()
    cat_cols = X_new.select_dtypes(exclude = "number").columns.tolist()
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy = "median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy = "most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown = "ignore"))]), cat_cols)
    ])
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("drop", FunctionTransformer(drop_useless)),
                     ("prep", prep),
                     ("model", model)])
# Employee Attrition Prediction : Report

## 1. Problem
The company wants to know which employees are likely to leave, so HR can talk to them early and keep them. This is a binary classification problem (left = 1, stayed = 0).

## 2. Data
- IBM HR Attrition dataset : 1470 employees, 35 columns, no missing values, no duplicates.
- Only about 16% of employees left, so the classes are imbalanced.
- 20% of the data (294 rows) was locked as a test set and used only once, at the end.

## 3. Method
- **EDA:**   5 charts (overtime, income, age, years at company, job role) on the train set.
- **New features:**   tenure group, income per year of experience, promotion gap ratio, years per company, average satisfaction.
- **Pipeline:**   ColumnTransformer (impute, scale, one-hot encode) inside a Pipeline, so there is no leakage in cross-validation.
- **Models:**   Logistic Regression, Random Forest and XGBoost (with 'scale_pos_weight' for imbalance). The best 2 were tuned with RandomizedSearchCV (scoring = ROC-AUC, 5-fold CV).
- **Chosen model:**   <<BEST_MODEL>> (cross-validation ROC-AUC <<CV_AUC>>).
- **Threshold:**   chosen to catch about 75% of leavers, because missing a leaver costs more than a wrong alarm.


### 4. Results (final test set, used once)
| Metric | Value |
|---|---|
| ROC-AUC | 0.815 |
| F1 | 0.476 |
| Recall | 0.638 |
| Precision | 0.380 |

confusion matrix (294 employees) : 198 correctly predicted to stay, 30 leavers caught, 17 leavers missed, 49 false alarms.

In simple words : the model catches about 6 out of 10 leavers, and about 4 out of 10 employees it flags really do leave.

Top factors behind the predictions : <<Top_5_FEATURES>>.

## 5. Limitations
- Recall on the test set (0.64) is lower than the 75% target set in cross-validation, because a threshold chosen on training data does not transfer perfectly to new data.
- The test set has only 47 leavers, so the scores can change a lot with a few employees.
- The data is a single snapshot, not a time series, and the dataset is a well-known sample, not our own company data.
- The model finds patterns, not causes. High overtime is linked to leaving, but it may not be the reason.


## 6. Recommendations
- Use the model as a **screening tool**   : HR checks flagged employees and does not take automatic decisions.
- Act on the top factors, for example review overtime and pay for the high-risk groups.
- Retrain every months with new data and check the threshold again.
- Collect more data on leavers (exit reasons, manager feedback) to improve recall.
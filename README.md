# Diabetes Prediction with Boosting Models

Comparison of boosting algorithms (Gradient Boosting, XGBoost, AdaBoost, LightGBM) to predict diabetes, with a focus on **recall for the diabetic class**: in a screening context, missing a diabetic patient is costlier than a false alarm.

Project completed as part of the 4Geeks Academy Data Science bootcamp (2025).

## Data

- Pima Indians Diabetes dataset (clinical variables such as pregnancies, glucose, blood pressure, insulin, BMI…), already cleaned and split in my previous Random Forest project.
- 513 training / 129 test samples, 7 features.
- Imbalanced target: about one third diabetic (test: 90 non-diabetic, 39 diabetic).

## Approach

1. Baseline models: Gradient Boosting, XGBoost, AdaBoost and LightGBM.
2. Hyperparameter tuning with `GridSearchCV` (5-fold CV) using **recall** as the scoring metric.
3. Class imbalance handled in LightGBM with `is_unbalance=True`, plus L1/L2 regularisation (`reg_alpha`, `reg_lambda`) and shallower trees to reduce overfitting.
4. Trained models saved with `joblib`.

## Results (test set)

| Model | Accuracy | Recall (diabetic) | F1 (diabetic) |
|---|---|---|---|
| Gradient Boosting | 0.81 | 0.56 | 0.65 |
| XGBoost | 0.81 | 0.59 | 0.65 |
| AdaBoost | **0.83** | 0.54 | **0.66** |
| AdaBoost (GridSearch, recall) | 0.78 | 0.56 | 0.60 |
| LightGBM (default) | 0.73 | 0.59 | 0.57 |
| LightGBM (balanced + regularised) | 0.72 | **0.64** | 0.58 |

## Key findings

- AdaBoost gives the best overall accuracy, but misses almost half of the diabetic patients.
- Default LightGBM overfits strongly (train accuracy 100 % vs. 73 % on test).
- Balancing classes and adding regularisation in LightGBM gives the best recall (0.64), trading some accuracy. This is the preferred option for a screening use case.
- All models struggle with the minority class, which points to the limits of a small dataset (~640 records).

## Possible improvements

- Tune the decision threshold using precision-recall curves.
- Try resampling (SMOTE) and probability calibration.
- Feature engineering (e.g. treat zeros in insulin or blood pressure as missing values).

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · joblib · Jupyter

## Repository structure

```
data/processed/     # train/test splits
models/             # saved models (.joblib)
src/
  explore.ipynb     # modelling and evaluation
  app.py            # code exported from the notebook
requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook src/explore.ipynb
```

Built on the 4Geeks Academy data science project template.

## Author

María Pais Fajin — [GitHub](https://github.com/Finarosalina) · [LinkedIn](https://www.linkedin.com/in/maria-pais-fajin)

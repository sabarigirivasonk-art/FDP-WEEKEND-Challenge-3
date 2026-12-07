[README.md](https://github.com/user-attachments/files/35965560/README.md)
# FDP-WEEKEND-Challenge-3
FDP-WEEKEND Challenge-3
# Tabular Classification Model Comparison

## Project overview
This project compares four supervised classification models on a real tabular binary-classification dataset:

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (RBF kernel)

It uses a stratified train/test split, 5-fold stratified cross-validation, and GridSearchCV tuning for Logistic Regression and Random Forest. It reports accuracy, precision, recall, F1, ROC-AUC, train/test accuracy gap, and a confusion matrix for every model.

## Dataset and source
**Breast Cancer Wisconsin (Diagnostic)**, loaded directly from `sklearn.datasets.load_breast_cancer(as_frame=True)`.

- Original source: UCI Machine Learning Repository.
- Dataset page: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- Scikit-learn loader documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
- 569 observations, 30 numeric features, binary target.
- Labels in scikit-learn: `0 = malignant`, `1 = benign`.
- Positive class for precision, recall and F1 is explicitly set to `1` (benign).

No separate CSV download is needed; scikit-learn fetches the bundled dataset locally.

## Files
```text
tabular_classification_model_comparison/
├── classification_comparison.py
├── README.md
├── requirements.txt
└── outputs/  (created automatically)
    ├── model_comparison.csv
    ├── tuning_summary.csv
    ├── class_balance.csv
    └── confusion_matrix_*.png
```

## How to run

### Google Colab
1. Upload `classification_comparison.py` and `requirements.txt` to a Colab notebook, or paste the script into a code cell.
2. Install packages:
   ```python
   !pip install -r requirements.txt
   ```
3. Run:
   ```python
   !python classification_comparison.py
   ```
4. The script prints the metrics and creates an `outputs` folder. To download all output files:
   ```python
   !zip -r outputs.zip outputs
   from google.colab import files
   files.download("outputs.zip")
   ```

### Local computer
Python 3.9 or newer:
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python classification_comparison.py
```

## Methodology and reproducibility
- Fixed random seed: `42`.
- One 80/20 stratified train/test split.
- 5-fold `StratifiedKFold` with shuffling and `random_state=42`.
- Grid search is performed only on the training partition; the held-out test set is not used for tuning.
- Logistic Regression grid: `C` and `class_weight`.
- Random Forest grid: number of trees, maximum depth and minimum leaf size.
- Grid search optimises F1 using the same 5-fold stratified CV.
- Median imputation is inside a scikit-learn pipeline.
- Standard scaling is applied inside the Logistic Regression and SVM pipelines. Tree models do not require scaling.
- Pipelines ensure preprocessing is fitted separately inside each CV training fold, preventing preprocessing leakage.
- The final test set is used for the final generalisation report.

## Metrics and interpretation
- **Accuracy:** proportion of all predictions that are correct.
- **Precision:** proportion of predicted benign cases that are truly benign.
- **Recall:** proportion of actual benign cases correctly identified.
- **F1:** harmonic mean of precision and recall.
- **ROC-AUC:** threshold-independent ranking metric for the binary target.
- **Confusion matrix:** counts of true and predicted malignant/benign cases.
- **Train-test accuracy gap:** train accuracy minus test accuracy; a large positive gap can indicate overfitting.

The dataset is not exactly class-balanced. The script prints class counts and uses stratification for both the hold-out split and CV folds. Accuracy is therefore not considered alone. Because this is a medical dataset, inspect malignant cases incorrectly classified as benign (false negatives) carefully. For a safety-focused application, malignant-class recall may be more important than overall accuracy. This exercise is an educational benchmark, not a clinical diagnostic tool.

## Sample console output
The following is an **illustrative output layout**, not a claim about measured scores. Run the script to obtain the actual values for your environment.

```text
DATASET
Rows: 569 | Features: 30
Class counts:
benign       357
malignant    212
Positive class for precision/recall: benign (label=1)

Tuning Logistic Regression...
Best CV F1: <computed by GridSearchCV>
Best parameters: <selected parameters>

Tuning Random Forest...
Best CV F1: <computed by GridSearchCV>
Best parameters: <selected parameters>

MODEL COMPARISON (sorted by test F1)
Model | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC |
Train Accuracy | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC
Logistic Regression | <computed> | <computed> | <computed> | <computed> | <computed> | ...
Decision Tree       | <computed> | <computed> | <computed> | <computed> | <computed> | ...
Random Forest       | <computed> | <computed> | <computed> | <computed> | <computed> | ...
SVM (RBF)           | <computed> | <computed> | <computed> | <computed> | <computed> | ...

RECOMMENDATION
Top model by held-out test F1: <selected from actual results>
```

The real numerical comparison is saved to `outputs/model_comparison.csv`; tuning choices are saved to `outputs/tuning_summary.csv`; class counts are saved to `outputs/class_balance.csv`; and four confusion-matrix images are saved in `outputs/`.

## Model recommendation
The script selects the model with the highest held-out test F1 (ROC-AUC is the tie-breaker). The written recommendation should refer to the actual printed results and discuss:

1. Test precision, recall, F1 and ROC-AUC.
2. Whether cross-validation and test scores are reasonably consistent.
3. Train-versus-test accuracy gap. A large gap suggests overfitting.
4. Class distribution and the confusion matrix, especially malignant cases predicted as benign.

A decision tree can overfit if it becomes too complex. Random Forest can reduce variance by averaging trees. Logistic Regression and SVM generally benefit from standardisation. Do not assume one algorithm is best in advance; use the measured results and error costs to justify the recommendation.

## Academic integrity
Run the experiment yourself, inspect the generated output, and write your final interpretation in your own words. To demonstrate your own work, change one experiment (for example, use a different random seed, tune SVM, or optimise recall instead of F1), rerun it, and explain how the results changed. Be prepared to explain the pipeline, stratification, cross-validation, tuning and confusion matrix.

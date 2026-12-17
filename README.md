# CodeAlpha_CreditScoring

Completed as part of the **CodeAlpha Machine Learning Internship** (Task 1: Credit Scoring Model).

**CreditPulse** predicts a borrower's creditworthiness and converts it into a **CIBIL-style score from 300 to 900**, with a what-if simulator.

## Live Demo
[Try CreditPulse](YOUR_APP_LINK)

## What it does
- Uses the German Credit dataset (1,000 applicants, 20 features)
- Feature engineering: monthly payment, amount per age, young-borrower and long-loan flags
- Handles class imbalance with SMOTE (applied only to training data)
- Compares Logistic Regression, Decision Tree and Random Forest
- Evaluates with Precision, Recall, F1-Score and ROC-AUC
- Converts default probability into a 300-900 score shown on a gauge
- What-if simulator shows how loan changes move the score

## Results
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.543 | 0.733 | 0.624 | 0.775 |
| Decision Tree | 0.467 | 0.583 | 0.519 | 0.714 |
| Random Forest | 0.667 | 0.433 | 0.525 | 0.791 |

Logistic Regression was chosen because it catches the most risky borrowers (highest recall) and converts cleanly into a score.

![ROC curves](roc_curves.png)
![Confusion matrix](confusion_matrix.png)
![Score distribution](score_distribution.png)

## Files
- `credit_scoring.ipynb`: full analysis notebook
- `app.py`: Streamlit app
- `credit_model.joblib`: trained model

## Tech stack
Python, scikit-learn, imbalanced-learn, Streamlit, Plotly, pandas

*For learning purposes only. Not financial advice.*

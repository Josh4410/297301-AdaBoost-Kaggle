# AdaBoost meets Kaggle: Loan Default Prediction

Assignment 1 for 297.301 Applied Machine Learning and Big Data Processing (Massey University).

AdaBoost with decision stumps implemented in Python from the class code, entered in an in-class Kaggle competition predicting loan defaults. Best public score: 0.916 AUC, 7th in class.

- Boosting loop: best stump per round, alpha weighting, sample re-weighting and normalisation
- Margin distribution analysis of ensemble confidence
- Alpha-multiplier experiments (0.05 to 2) tracking effective sample size, features used and train/test error
- Precision/recall threshold analysis and engineered features
- Post-training pruning by alpha rank
- XGBoost baseline trained on AWS SageMaker with data staged in S3

## Files

| File | What it is |
|---|---|
| `Assignment 1 Notebook Template.ipynb` | The notebook with code, outputs and discussion |
| `Assignment 1 Notebook Template.html` | The same notebook rendered as HTML |
| `submission.csv` | Kaggle submission (ensemble vote sums, scored on AUC) |
| `KaggleScreenshot.png` | Public leaderboard scores |

The competition's `train.csv` and `test.csv` are not included. The AWS account ID in the SageMaker role ARN is replaced with `<ACCOUNT_ID>`.

# Indian Banking Transaction Classification

A classification project on Indian banking transactions (UPI, NetBanking, Card, ATM).
It does two things: predicts the spending category of a transaction, and flags suspicious transactions.

The second part was the interesting one for me. Suspicious transactions are rare (around 4% here),
so a model can look 96% accurate by simply saying "not suspicious" every time - and be completely useless.
That is why I look at precision and recall for that class, not just accuracy.

## What it does
- Generates 6,000 transactions across Food, Shopping, Travel, Bills, Entertainment, Transfers and Groceries
- Trains a Random Forest to classify transaction category - with a confusion matrix chart
- Trains a second, class-balanced Random Forest to flag suspicious transactions (large amount + odd hour pattern)
- Reports per-class precision/recall, not just headline accuracy

## Tech used
Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

## How to run
```bash
pip install -r requirements.txt
python train_model.py
```
See `output/metrics.json` and `output/confusion_matrix.png`.

## Key findings
- Category classification is strong because amount ranges differ a lot between categories.
- Bills vs Shopping gets confused the most - their amount ranges overlap.
- For suspicious detection, using class_weight="balanced" improved recall a lot. Missing a fraud is worse than a false alarm.

## Next step
Try this on an anonymised real transaction dataset and compare - synthetic patterns are always cleaner than real fraud.

---
Owais Rashid Bhat - BCA (AI & ML), Lovely Professional University

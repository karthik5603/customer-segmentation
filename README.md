# Customer Segmentation and Repeat-Purchase Prediction

Which customers matter most, and which of them will buy again in the next 60 days?
This project answers both questions on ~540,000 real e-commerce transactions.

**Data:** [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail). A UK online gift shop, Dec 2010 to Dec 2011, many wholesale customers.

## Results at a glance

| | |
|---|---|
| Clean data | 388k invoice lines, 4,324 customers, £8.3M revenue |
| Revenue concentration | Top 20% of customers bring **74%** of revenue |
| Segments (K-Means, k=4) | Champions (16% of customers, **64% of revenue**), At Risk, New / Promising, Lost |
| Best model | Logistic Regression, **ROC-AUC 0.74** on a future, unseen period (RF and XGBoost within 0.01) |
| Targeting lift | Top 20% of the model's list: **83%** actually bought, vs 48% if you pick at random |
| Action list | 67 high-value customers with < 50% chance of returning → win-back campaign |

![segments](figures/06_segments.png)

## Method

1. **Cleaning:** drop rows with no customer ID; remove cancellations *and the original orders they cancel*; drop zero/negative prices, postage and fee codes, duplicates.
2. **RFM features:** Recency (days since last order), Frequency (number of orders), Monetary (total spend).
3. **Segmentation:** log transform + standard scaling, K-Means; k chosen with elbow and silhouette; clusters named by a rule on their centres.
4. **Prediction without leakage:** features computed only *before* a cutoff date; label = bought in the 60 days *after* it. Train on cutoff 12 Aug 2011, test on cutoff 11 Oct 2011 (chronological split).
5. **Models:** recency-rule baseline vs Logistic Regression vs Random Forest vs XGBoost. Metrics: ROC-AUC, PR-AUC, precision/recall/F1, Precision@Top20%.
6. **Business output:** every customer scored with a probability + segment, exported to `customer_scores.csv`.

**Key finding:** the three models perform almost the same. Good behavioural features mattered more than the choice of algorithm.

## Files

| File | What it is |
|---|---|
| `REPORT.md` | Written project report |
| `customer_segmentation.ipynb` | The full project with explanations and outputs. Start here |
| `customer_segmentation.py` | Same code as a plain Python script (easier to read and diff) |
| `figures/` | All charts |
| `customer_scores.csv` | Each customer's features, segment and probability of buying in the next 60 days |
| `segment_profile.csv`, `model_results.csv` | Summary tables |
| `data/` | Raw data (not uploaded to GitHub, too large) |

## How to run

```bash
# in Miniforge Prompt / Anaconda Prompt, inside this folder
pip install -r requirements.txt
jupyter notebook customer_segmentation.ipynb
```
Then Kernel → Restart & Run All. The first run reads the Excel file (about 1 minute) and saves a CSV copy. Later runs take ~40 seconds.

## Limitations and next steps
- One year from one shop, so Christmas seasonality affects the train and test windows differently.
- Only transactions: no browsing, email or demographic data.
- Next: predict *how much* customers will spend (CLV, BG/NBD + Gamma-Gamma), time-series cross-validation for tuning, SHAP explanations per customer.

---

# Study guide (for the presentation and interviews)

Questions you are likely to get, with short answers in your own words.

**1. Why RFM?**
It's the standard, explainable way to describe purchasing behaviour with three numbers. Marketing teams already understand it, so the segments are easy to act on.

**2. Why log-transform and scale before K-Means?**
K-Means uses distances. Monetary goes up to £278k while Frequency goes up to ~200, so without scaling, money decides everything. The log fixes the skew (a few huge customers), and scaling gives all three features equal weight.

**3. How did you choose k = 4?**
Elbow curve + silhouette. k=2 had the best silhouette (0.43) but "good vs bad" is too crude to act on. k=3 and k=4 tied (0.34), and k=4 gives four groups with distinct marketing actions. It's a business judgment backed by the metrics.

**4. What is data leakage and how did you avoid it?**
Leakage is when the model sees information during training that it wouldn't have at prediction time. I computed features only from data before a cutoff date and the label from the 60 days after it. I also trained on an earlier period and tested on a later one instead of a random split.

**5. Why not use accuracy?**
Accuracy hides what matters. The business question is ranking: "who should we contact first?" ROC-AUC and Precision@Top20% measure exactly that.

**6. Why did Logistic Regression win against XGBoost?**
The signal is mostly simple and monotonic ("more past orders → more likely to buy again"). After the log transform, a linear model captures it well. The tree models can't find much extra structure in ~3,000 customers with 12 features. And simpler models are easier to explain and maintain.

**7. Why does Recency look unimportant in Logistic Regression?**
Multicollinearity. Recency, Orders_last30d, Orders_last90d and Frequency all measure activity, so they share the credit. The group of activity features is what matters.

**8. Your ROC-AUC is 0.74. Is that good?**
Good for transaction-only data. It's clearly above the baseline (0.67) and gives 83% precision in the top 20% vs 48% random. A score near 0.95 would actually make me suspect leakage.

**9. Why do "At Risk" customers have a higher probability than "New" ones?**
"At Risk" here means valuable repeat buyers who haven't ordered for ~2 months. Many of them still return. The segment tells you the *group*; the model tells you *which individuals* are slipping. That's why the project combines both methods.

**10. How would this be used in a company?**
Re-score customers every week. Champions get loyalty perks. High-value customers with low probability get a win-back offer. The marketing budget decides the threshold (e.g. contact the top 20%).

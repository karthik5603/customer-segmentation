# Customer Segmentation and Repeat-Purchase Prediction

Karthik Reddy Chilkuri

Dataset: UCI Online Retail
Tools: Python, pandas, scikit-learn, XGBoost, matplotlib


## 1. Why I did this project

Every shop wants to know two things about its customers: who they are, and who will come back. An online shop with thousands of customers cannot send the same offer to everyone, because the marketing budget is limited. So I wanted to answer two questions with real data:

1. What kinds of customers does the shop have?
2. Which customers will buy again in the next 60 days?

For the first question I used clustering (K-Means). For the second I trained classification models. I liked this idea because it uses both unsupervised and supervised learning in one project, and the result is something a business can actually use.


## 2. The data

I used the Online Retail dataset from the UCI Machine Learning Repository. It has all sales of a UK online gift shop from 1 December 2010 to 9 December 2011. Many of the customers are wholesalers, so some orders are very big.

The raw file has 541,909 rows and 8 columns (InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country).

One thing I had to understand first: one row is not one order. One row is one product on an invoice. If a customer buys five products in one order, that order has five rows.


## 3. Cleaning the data

The data had a lot of problems, so cleaning took more thought than I expected. These are the steps I did, in order:

| Step | Rows left |
|---|---|
| Raw data | 541,909 |
| Removed rows without a CustomerID | 406,829 |
| Removed cancellations (invoice number starts with "C") | 397,924 |
| Kept only positive quantity and price | 397,884 |
| Removed the original purchases that were later cancelled | 395,015 |
| Removed postage, bank fees and other non-product codes | 393,526 |
| Removed duplicate rows | 388,385 |

I removed rows without a CustomerID because my whole analysis is per customer. A sale that does not belong to anyone is useless here.

The most interesting problem was the cancellations. At first I only removed the cancellation rows. But when I looked at the results, one customer appeared as the best customer with £168,000 spent. When I checked him, he had ordered 80,995 units of one product and cancelled it right away. The cancellation was gone, but the original order was still there. So I matched every cancellation with the purchase it cancelled (same customer, same product, same quantity) and removed both. This was a good lesson for me: always check the results that look too good.

After cleaning I had 388,385 rows, 4,324 customers, 18,279 invoices and £8.31 million of revenue.


## 4. First look at the data

Before building any model I looked at the data with a few charts.

Sales are much higher from September to November. That makes sense for a gift shop, because people buy for Christmas. December 2011 looks low only because the data stops on 9 December. (figures/01_monthly_revenue.png)

The UK is the main market, with 90% of the customers and 82% of the revenue.

The finding that surprised me most: the top 20% of customers bring 74% of the revenue. This is close to the famous 80/20 rule. It also shows why this project matters: if a few customers bring most of the money, the shop must know who they are. (figures/02_pareto.png)


## 5. RFM features

To study customers, I needed one row per customer instead of one row per product. I used RFM, which is a common method in marketing:

- Recency: how many days since the last purchase
- Frequency: how many different orders
- Monetary: how much money in total

I measured everything from 10 December 2011, the day after the last sale.

| | Recency (days) | Frequency (orders) | Monetary (£) |
|---|---|---|---|
| Median | 50 | 2 | 656 |
| Maximum | 373 | 203 | 278,742 |

The difference between the median and the maximum shows that the data is very skewed. Most customers buy a little, and a few buy a huge amount. (figures/03_rfm_raw.png)


## 6. Customer segmentation with K-Means

### 6.1 Preparing the features

K-Means puts customers into groups based on distance. Because Monetary goes up to £278,742 and Frequency only goes up to 203, money would decide almost everything. To fix this I did two things:

1. A log transform, log(1 + x), so that very large values become smaller
2. Standard scaling, so all three features have the same scale

(figures/04_rfm_scaled.png)

### 6.2 Choosing the number of clusters

I tested k from 2 to 8 and looked at the elbow chart and the silhouette score.

| k | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Silhouette | 0.43 | 0.34 | 0.34 | 0.32 | 0.31 |

k = 2 had the highest score, but two groups (good and bad customers) are not very useful for marketing. k = 3 and k = 4 had the same score, and the elbow chart starts to flatten around 4. I chose k = 4 because it gives four groups that each need a different action. This was partly a business decision, not only a number. (figures/05_choose_k.png)

### 6.3 The four segments

K-Means only gives numbers (cluster 0, 1, 2, 3), so I looked at the averages of each cluster and gave them names:

| Segment | Customers | % of customers | % of revenue | Median recency | Median orders | Median spend |
|---|---|---|---|---|---|---|
| Champions | 680 | 15.7% | 64.3% | 8 days | 10 | £3,707 |
| At Risk | 1,189 | 27.5% | 23.7% | 52 days | 4 | £1,324 |
| New / Promising | 811 | 18.8% | 5.3% | 16 days | 2 | £467 |
| Lost / Hibernating | 1,644 | 38.0% | 6.7% | 173 days | 1 | £290 |

(figures/06_segments.png)

What I would suggest to the shop for each group:

- Champions: keep them happy with loyalty rewards. They do not need discounts.
- At Risk: they were good customers but have not ordered for about two months. Send them a win-back offer now.
- New / Promising: they bought recently but only once or twice. Give them a reason to order again.
- Lost / Hibernating: only cheap reminder emails, because spending money here gives little back.

The main result is that only 16% of the customers (Champions) bring 64% of the revenue.

The segmentation only describes what happened in the past. It cannot tell me who will buy next month. That is why I built the second part.


## 7. Predicting repeat purchases

### 7.1 What I predict

For each customer I predict:
1 = buys at least once in the next 60 days
0 = does not buy

### 7.2 Avoiding data leakage

This was the part I had to think about most. If I build the features from all the data and then label customers who bought in the last 60 days, the features already include the purchases I want to predict. The model would look great in testing but would not work in real life. This is called data leakage.

To avoid it, I used a cutoff date. The features only use data from before the cutoff, and the label only looks at the 60 days after it. I did this two times:

| Set | Features from data before | Label period | Customers | Bought again |
|---|---|---|---|---|
| Training | 12 Aug 2011 | 12 Aug to 10 Oct 2011 | 3,211 | 41.8% |
| Test | 11 Oct 2011 | 11 Oct to 9 Dec 2011 | 3,730 | 47.6% |

So the model learns from an older period and is tested on a newer period it has never seen. I did not use a random train/test split, because in real life you always predict the future from the past.

### 7.3 Features

Besides RFM, I added features that describe how a customer usually buys:

| Feature | Meaning |
|---|---|
| Recency | Days since last purchase |
| Frequency | Number of orders |
| Monetary | Total spend |
| Tenure | Days since first purchase |
| AvgOrderValue | Average spend per order |
| UniqueProducts | Number of different products |
| AvgItemsPerOrder | Average units per order |
| AvgDaysBetweenOrders | Average gap between two orders |
| Orders_last30d | Orders in the last 30 days |
| Orders_last90d | Orders in the last 90 days |
| Returns | Number of cancelled invoices |
| IsUK | 1 if the customer is in the UK |

My idea behind AvgDaysBetweenOrders was simple: if someone orders every 20 days, they will very likely order in the next 60 days. I used a log transform for the skewed features.

### 7.4 Models

I started with a simple rule as a baseline: "the more recently someone bought, the more likely they buy again". If my models could not beat this rule, there would be no reason to use machine learning.

Then I trained three models:
- Logistic Regression
- Random Forest (400 trees)
- XGBoost (400 trees)

I used class weights so the models do not ignore one of the classes.

### 7.5 How I measured the results

- ROC-AUC: how well the model ranks buyers above non-buyers. 0.5 is random, 1.0 is perfect.
- PR-AUC, precision, recall and F1 (with a threshold of 0.5)
- Precision in the top 20%: if the shop contacts only the 20% of customers with the highest scores, how many of them really buy? I think this is the most useful number for a marketing team.

I did not use accuracy, because the question is about ranking customers, and accuracy does not show that.

### 7.6 Results on the test period

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Precision in top 20% |
|---|---|---|---|---|---|---|
| Baseline rule | 0.665 | 0.595 | - | - | - | 0.618 |
| Logistic Regression | 0.744 | 0.753 | 0.684 | 0.632 | 0.657 | 0.834 |
| Random Forest | 0.733 | 0.744 | 0.693 | 0.568 | 0.625 | 0.832 |
| XGBoost | 0.736 | 0.746 | 0.690 | 0.586 | 0.634 | 0.836 |

(figures/07_roc_pr.png, figures/08_confusion.png)

What I learned from these results:

1. All three models are clearly better than the simple rule.
2. If the shop contacts the top 20% of my list, about 83% of them really buy. Choosing customers at random would give only 48%.
3. I expected XGBoost to win clearly, but the three models are almost the same. I think this is because the features already carry most of the information. I chose Logistic Regression as the final model because it is the simplest and easiest to explain.
4. A ROC-AUC of 0.74 is good but not perfect. I only have sales data, with no website visits, emails or customer details. A much higher score would actually make me suspect leakage.

### 7.7 Which features matter

In all three models Frequency was the most important feature, then Monetary and recent activity. In simple words: customers who already have a buying habit keep buying. (figures/09_importance.png)

One thing confused me at first. In Logistic Regression, Recency got a very small weight. After looking into it, I understood that Recency, Frequency and recent orders all measure almost the same thing (how active a customer is), so they share the effect between them. This is called multicollinearity. So recency is still important, it just overlaps with the other features.


## 8. Putting both parts together

In the last step I retrained the final model on the newest period and gave every customer a probability of buying in the next 60 days. Then I compared these probabilities with the segments.

| Segment | Average probability of buying in the next 60 days |
|---|---|
| Champions | 88% |
| At Risk | 64% |
| New / Promising | 51% |
| Lost / Hibernating | 31% |

(figures/10_proba_by_segment.png)

I built the segments and the model separately, so it was good to see that they agree. The At Risk group was the most interesting. Its average is 64%, but the probabilities inside the group are very different. The segment tells me that this group needs attention, and the model tells me which customers in it are really leaving.

At the end I made a win-back list: 67 customers who are in the top 25% by spend but have less than a 50% chance of buying again. These are the customers the shop should contact first. All scores are saved in customer_scores.csv.


## 9. Conclusion

- A small group of customers brings most of the money: 16% of customers (Champions) bring 64% of the revenue.
- K-Means gave four clear segments, and each one needs a different marketing action.
- I can predict repeat purchases with a ROC-AUC of 0.74 on a future period, without data leakage.
- With my model, 83% of the contacted customers are real buyers, compared to 48% at random.
- Good features helped more than a complex model.


## 10. Limitations and what I would do next

Limitations:

- I only had one year of data from one shop. The Christmas season affects my training and test periods in different ways.
- I only had sales data. Website visits, emails or customer age could make the predictions better.
- I used 0.5 as the threshold. In a real company the threshold would depend on how many customers the budget allows to contact.

Next steps:

- Predict how much each customer will spend in the future (customer lifetime value)
- Tune the models with time-based cross-validation
- Add product category features
- Use SHAP to explain the prediction for each single customer


## Reference

Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

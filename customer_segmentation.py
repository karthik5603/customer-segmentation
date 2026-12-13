# %% [markdown]
# # Customer Segmentation and Repeat-Purchase Prediction
# **Author:** Karthik Reddy Chilkuri
# **Data:** UCI Online Retail (UK online gift shop, Dec 2010 – Dec 2011, ~540k invoice lines)
#
# ## The business question
# An online shop has thousands of customers. Marketing budget is limited. Two questions:
#
# 1. **Who are our customers?** Group them into segments (Champions, At Risk, …) so each group gets a different treatment.
# 2. **Who will buy again in the next 60 days?** Rank customers by probability so we know who to target, and who is slipping away.
#
# Part 1 is **unsupervised learning** (no labels, we let K-Means find groups).
# Part 2 is **supervised learning** (we create a yes/no label from history and train classifiers).
#
# ## Roadmap
# 1. Load the data
# 2. Clean it
# 3. Explore it (EDA)
# 4. Build RFM features
# 5. Segment with K-Means
# 6. Build a time-based dataset for prediction (no leakage)
# 7. Train and compare Logistic Regression, Random Forest, XGBoost
# 8. Interpret the results in business terms

# %%
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, roc_auc_score, average_precision_score,
                             precision_score, recall_score, f1_score, roc_curve,
                             precision_recall_curve, confusion_matrix)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

sns.set_theme(style="whitegrid")
pd.set_option("display.float_format", lambda x: f"{x:,.2f}")
RANDOM_STATE = 42
FIG_DIR = Path("figures"); FIG_DIR.mkdir(exist_ok=True)

def save(fig, name):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=120, bbox_inches="tight")

# %% [markdown]
# ## 1. Load the data
# The raw file is Excel and takes about a minute to read, so the first run saves a CSV copy.
# Next runs load the CSV in a few seconds.
#
# Columns:
#
# | Column | Meaning |
# |---|---|
# | InvoiceNo | Order number. Starts with **"C"** if it is a cancellation |
# | StockCode / Description | Product |
# | Quantity | Units on this line (negative for returns) |
# | InvoiceDate | Date and time of the order |
# | UnitPrice | Price per unit in GBP (£) |
# | CustomerID | Customer number (sometimes missing) |
# | Country | Customer country |
#
# One row = one product line of one invoice, not one order.

# %%
DATA_DIR = Path("data")
CSV_PATH = DATA_DIR / "online_retail.csv"
XLSX_PATH = DATA_DIR / "Online Retail.xlsx"

if CSV_PATH.exists():
    raw = pd.read_csv(CSV_PATH, dtype={"InvoiceNo": str, "StockCode": str},
                      parse_dates=["InvoiceDate"])
else:
    raw = pd.read_excel(XLSX_PATH, dtype={"InvoiceNo": str, "StockCode": str})
    raw.to_csv(CSV_PATH, index=False)

print(raw.shape)
raw.head()

# %%
raw.info()

# %%
raw.describe()

# %% [markdown]
# **What to notice:** Quantity and UnitPrice have negative minimums and huge maximums. CustomerID has far fewer non-null values than the other columns. Both need cleaning before we can trust anything.

# %% [markdown]
# ## 2. Clean the data
# Each rule has a reason. Write these reasons down: interviewers ask "why did you drop that?".
#
# | Rule | Why |
# |---|---|
# | Drop rows with no CustomerID | We analyse *customers*. A sale we can't link to a person is useless here |
# | Drop cancellations (InvoiceNo starts with "C") | They are returns, not purchases. We count them separately as a feature |
# | Keep Quantity > 0 and UnitPrice > 0 | Zero/negative values are adjustments, damaged stock or data errors |
# | Drop non-product codes (POST, M, BANK CHARGES…) | Postage and manual fees are not real products |
# | Remove the purchase each cancellation refers to | Otherwise an order that was ordered and cancelled still counts as revenue |
# | Drop exact duplicate rows | The same line entered twice would double-count revenue |

# %%
df = raw.copy()
log = {"raw rows": len(df)}

df = df.dropna(subset=["CustomerID"])
log["after dropping missing CustomerID"] = len(df)

df["CustomerID"] = df["CustomerID"].astype(int)
df["InvoiceNo"] = df["InvoiceNo"].astype(str)
df["IsCancel"] = df["InvoiceNo"].str.startswith("C")

# keep cancellations aside: number of returns per customer is a useful signal later
cancels = df[df["IsCancel"]].copy()
df = df[~df["IsCancel"]]
log["after removing cancellations"] = len(df)

df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
log["after Quantity>0 and UnitPrice>0"] = len(df)

# Removing the "C" rows is not enough: the ORIGINAL order they cancel is still in the data.
# Match each cancellation to the latest earlier purchase of the same customer, product and quantity,
# and remove that purchase too. Otherwise a customer who ordered 80,995 units and cancelled
# the same minute looks like our biggest spender.
c = cancels[["CustomerID", "StockCode", "Quantity", "InvoiceDate"]].copy()
c["Quantity"] = -c["Quantity"]
c["cancel_id"] = range(len(c))
p = df[["CustomerID", "StockCode", "Quantity", "InvoiceDate"]].reset_index()
m = c.merge(p, on=["CustomerID", "StockCode", "Quantity"], suffixes=("_c", "_p"))
m = m[m["InvoiceDate_p"] <= m["InvoiceDate_c"]]
matched = (m.sort_values("InvoiceDate_p").groupby("cancel_id").tail(1)["index"].unique())
df = df.drop(index=matched)
log["after removing purchases that were later cancelled"] = len(df)

non_products = {"POST", "D", "DOT", "M", "BANK CHARGES", "C2", "CRUK", "PADS", "AMAZONFEE", "S", "B"}
df = df[~df["StockCode"].str.upper().isin(non_products)]
log["after removing non-product codes"] = len(df)

df = df.drop_duplicates()
log["after dropping duplicates"] = len(df)

df["Revenue"] = df["Quantity"] * df["UnitPrice"]

pd.Series(log, name="rows").to_frame()

# %%
print(f"Customers: {df['CustomerID'].nunique():,}")
print(f"Invoices:  {df['InvoiceNo'].nunique():,}")
print(f"Products:  {df['StockCode'].nunique():,}")
print(f"Date range: {df['InvoiceDate'].min().date()} to {df['InvoiceDate'].max().date()}")
print(f"Revenue:   £{df['Revenue'].sum():,.0f}")

# %% [markdown]
# **Outliers.** A few orders are enormous (e.g. one customer ordering 80,995 units and cancelling it). Because we removed both the cancellations *and* the purchases they cancelled, those fake giant orders are gone. We keep the remaining large wholesale orders: they are real customers, and the shop says many of its customers are wholesalers. Later we use a **log transform** so these big values don't dominate the clustering.

# %% [markdown]
# ## 3. Exploratory Data Analysis
# Look before you model. Three quick questions: how do sales move over time, where do customers come from, and how unequal is customer value?

# %%
monthly = df.set_index("InvoiceDate").resample("MS")["Revenue"].sum()
fig, ax = plt.subplots(figsize=(10, 4))
monthly.plot(ax=ax, marker="o")
ax.set_title("Monthly revenue (£)"); ax.set_xlabel(""); ax.set_ylabel("£")
save(fig, "01_monthly_revenue"); plt.show()

# %% [markdown]
# Sales climb sharply in autumn (gift-shop Christmas season). December 2011 looks low only because the data stops on 9 December. **This seasonality matters later**: a customer's chance of buying depends on the time of year, which is why our train and test windows must be chosen carefully.

# %%
country = (df.groupby("Country")
             .agg(customers=("CustomerID", "nunique"), revenue=("Revenue", "sum"))
             .sort_values("revenue", ascending=False))
country["revenue_share_%"] = 100 * country["revenue"] / country["revenue"].sum()
country.head(8)

# %%
cust_rev = df.groupby("CustomerID")["Revenue"].sum().sort_values(ascending=False)
top20_share = cust_rev.head(int(len(cust_rev) * 0.2)).sum() / cust_rev.sum()
print(f"Top 20% of customers bring {top20_share:.0%} of revenue")

fig, ax = plt.subplots(figsize=(7, 4))
cum = cust_rev.cumsum() / cust_rev.sum()
ax.plot(np.arange(1, len(cum) + 1) / len(cum) * 100, cum.values * 100)
ax.axvline(20, ls="--", c="grey")
ax.set_xlabel("% of customers (sorted by revenue)"); ax.set_ylabel("% of revenue")
ax.set_title("Revenue concentration (Pareto curve)")
save(fig, "02_pareto"); plt.show()

# %% [markdown]
# This is the **Pareto principle** (80/20 rule) in real data. A small group of customers produces most of the money, so knowing *who* they are, and keeping them, is worth a lot. That is exactly what segmentation does.

# %% [markdown]
# ## 4. RFM features
# RFM is the classic way marketers describe a customer with three numbers:
#
# - **Recency**: days since the last purchase. *Lower is better* (they bought recently).
# - **Frequency**: number of separate orders (invoices). *Higher is better.*
# - **Monetary**: total money spent. *Higher is better.*
#
# We measure everything from a **snapshot date** = the day after the last transaction, as if we were standing on that day looking back.
#
# We build the RFM function once and reuse it in Part 2 with different snapshot dates.

# %%
def rfm_table(tx: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    """RFM per customer using only transactions strictly before `snapshot`."""
    tx = tx[tx["InvoiceDate"] < snapshot]
    rfm = tx.groupby("CustomerID").agg(
        LastPurchase=("InvoiceDate", "max"),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("Revenue", "sum"),
    )
    rfm["Recency"] = (snapshot - rfm["LastPurchase"]).dt.days
    return rfm[["Recency", "Frequency", "Monetary"]]

snapshot = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
rfm = rfm_table(df, snapshot)
print("Snapshot date:", snapshot.date())
rfm.describe()

# %%
fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
for ax, col in zip(axes, ["Recency", "Frequency", "Monetary"]):
    sns.histplot(rfm[col], bins=50, ax=ax); ax.set_title(col)
save(fig, "03_rfm_raw"); plt.show()

# %% [markdown]
# All three are **heavily right-skewed**: most customers bought once or twice for a small amount, a few bought hundreds of times.
#
# Why that's a problem: K-Means measures *distance*. If Monetary ranges from £3 to £280,000 and Frequency from 1 to 200, Monetary dominates every distance and the clusters are basically "the 5 richest customers vs everyone else".
#
# Fix, in two steps:
# 1. **log(1 + x)** squeezes big values, so the skewed distributions look more like bell curves.
# 2. **StandardScaler** puts all three on the same scale (mean 0, standard deviation 1), so each feature gets an equal vote.

# %%
rfm_log = np.log1p(rfm)
scaler = StandardScaler()
X_seg = scaler.fit_transform(rfm_log)

fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
for i, (ax, col) in enumerate(zip(axes, rfm.columns)):
    sns.histplot(X_seg[:, i], bins=50, ax=ax); ax.set_title(f"{col} (log + scaled)")
save(fig, "04_rfm_scaled"); plt.show()

# %% [markdown]
# ## 5. Segmentation with K-Means
# **How K-Means works (in 4 lines):**
# 1. Pick *k* random centre points.
# 2. Assign every customer to the nearest centre.
# 3. Move each centre to the average of its customers.
# 4. Repeat 2–3 until nothing changes.
#
# K-Means needs us to choose **k**. Two standard tools:
# - **Elbow method:** plot *inertia* (total distance of customers to their centre). It always falls as k grows. We look for the "elbow" where adding clusters stops helping much.
# - **Silhouette score** (−1 to 1): how close each customer is to its own cluster vs the next one. Higher = cleaner separation.

# %%
ks = range(2, 9)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X_seg)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(X_seg, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(list(ks), inertia, marker="o"); axes[0].set_title("Elbow: inertia vs k"); axes[0].set_xlabel("k")
axes[1].plot(list(ks), sil, marker="o", c="tab:orange"); axes[1].set_title("Silhouette vs k"); axes[1].set_xlabel("k")
save(fig, "05_choose_k"); plt.show()
pd.DataFrame({"k": list(ks), "inertia": inertia, "silhouette": sil}).round(3)

# %% [markdown]
# **Choosing k.** k=2 usually scores the best silhouette, but "good customers vs bad customers" is too crude for marketing. We pick **k = 4**: the elbow flattens around there, the silhouette is still reasonable, and four groups are easy to name and act on. This is a judgment call, and saying so openly in your presentation is a strength, not a weakness.

# %%
K = 4
kmeans = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE).fit(X_seg)
rfm["Cluster"] = kmeans.labels_

profile = rfm.groupby("Cluster").agg(
    Customers=("Recency", "size"),
    Recency_median=("Recency", "median"),
    Frequency_median=("Frequency", "median"),
    Monetary_median=("Monetary", "median"),
    Revenue_total=("Monetary", "sum"),
)
profile["Revenue_share_%"] = 100 * profile["Revenue_total"] / profile["Revenue_total"].sum()
profile.sort_values("Monetary_median", ascending=False)

# %% [markdown]
# ### Naming the clusters
# K-Means only gives numbers (0, 1, 2, 3). *We* give them meaning by reading the profile table.
# The cluster numbers change between runs, so we name them with a rule instead of by hand:
# - highest value score → **Champions** (recent, frequent, big spenders)
# - lowest value score → **Lost / Hibernating** (long gone, bought little)
# - of the two middle clusters, the one that bought **more recently** → **New / Promising**; the other → **At Risk** (used to buy decently, haven't come back)
#
# The "value score" is just the cluster centre in scaled units: Frequency + Monetary − Recency.

# %%
centres = pd.DataFrame(kmeans.cluster_centers_, columns=["Recency", "Frequency", "Monetary"])
centres["value"] = centres["Frequency"] + centres["Monetary"] - centres["Recency"]
order = centres["value"].sort_values(ascending=False).index.tolist()
best, mid1, mid2, worst = order
mid_new, mid_risk = sorted([mid1, mid2], key=lambda c: centres.loc[c, "Recency"])
names = {best: "Champions", mid_new: "New / Promising", mid_risk: "At Risk", worst: "Lost / Hibernating"}
rfm["Segment"] = rfm["Cluster"].map(names)

seg_order = ["Champions", "New / Promising", "At Risk", "Lost / Hibernating"]
seg_profile = (rfm.groupby("Segment")
                  .agg(Customers=("Recency", "size"),
                       Recency_days=("Recency", "median"),
                       Orders=("Frequency", "median"),
                       Spend_GBP=("Monetary", "median"),
                       Revenue=("Monetary", "sum"))
                  .reindex(seg_order))
seg_profile["Customer_%"] = 100 * seg_profile["Customers"] / seg_profile["Customers"].sum()
seg_profile["Revenue_%"] = 100 * seg_profile["Revenue"] / seg_profile["Revenue"].sum()
seg_profile.drop(columns="Revenue")

# %%
palette = dict(zip(seg_order, ["#2a9d8f", "#e9c46a", "#f4a261", "#9aa5b1"]))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
seg_profile[["Customer_%", "Revenue_%"]].plot.bar(ax=axes[0], color=["#9aa5b1", "#2a9d8f"])
axes[0].set_title("Share of customers vs share of revenue"); axes[0].set_xlabel(""); axes[0].tick_params(axis="x", rotation=15)
sns.scatterplot(data=rfm, x="Recency", y="Monetary", hue="Segment", hue_order=seg_order,
                palette=palette, s=12, alpha=0.6, ax=axes[1])
axes[1].set_yscale("log"); axes[1].set_title("Recency vs Monetary by segment")
save(fig, "06_segments"); plt.show()

# %% [markdown]
# ### Reading the segments (business view)
# | Segment | Who they are | What marketing should do |
# |---|---|---|
# | **Champions** | Bought recently, often, a lot | Reward and retain: loyalty perks, early access, ask for reviews. Don't waste discounts on them |
# | **New / Promising** | Recent but few orders so far | Onboard: second-purchase offer, welcome series |
# | **At Risk** | Were decent customers, but haven't been back in a while | Win-back campaign *now*, before they become Lost |
# | **Lost / Hibernating** | Long gone, bought little | Cheap reactivation emails only, low budget |
#
# The striking result (check the bar chart): a minority of customers, the Champions, bring most of the revenue. That's the Pareto curve again, now with names attached.
#
# **Limitation:** segmentation describes the *past*. It doesn't directly tell us who will buy next. That's Part 2.

# %% [markdown]
# ## 6. Prediction setup: will the customer buy again in the next 60 days?
#
# ### The data-leakage trap
# A naive approach: compute RFM on all data, label "bought in the last 60 days", then do a random train/test split. **That's wrong.** The features would be computed using the very purchases we are trying to predict, and test customers would share time periods with training customers. The model would look brilliant and fail in real life.
#
# ### The correct approach: a cutoff date
# Imagine standing on a **cutoff date**. You may only use what happened *before* it (features). The label is what happens in the *60 days after* it.
#
# ```
#   |------ history (features) ------| cutoff |--- next 60 days (label) ---|
# ```
#
# We build this twice, at two different cutoffs:
#
# | Set | Features use data before | Label window |
# |---|---|---|
# | **Train** | 12 Aug 2011 | 12 Aug → 10 Oct 2011 |
# | **Test** | 11 Oct 2011 | 11 Oct → 9 Dec 2011 (end of data) |
#
# The model learns from the older period and is tested on a later period it has never seen. That's a **chronological split**, the same situation as deploying it for real.

# %%
HORIZON = pd.Timedelta(days=60)
end_date = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)
test_cutoff = end_date - HORIZON
train_cutoff = test_cutoff - HORIZON
print("Train cutoff:", train_cutoff.date(), "| Test cutoff:", test_cutoff.date(), "| Data end:", end_date.date())

def build_dataset(tx, cx, cutoff, horizon=HORIZON):
    """Features from tx before cutoff; label = any purchase in [cutoff, cutoff + horizon)."""
    hist = tx[tx["InvoiceDate"] < cutoff]
    feats = rfm_table(tx, cutoff)

    g = hist.groupby("CustomerID")
    feats["Tenure"] = (cutoff - g["InvoiceDate"].min()).dt.days           # days since first purchase
    feats["AvgOrderValue"] = feats["Monetary"] / feats["Frequency"]
    feats["UniqueProducts"] = g["StockCode"].nunique()
    feats["AvgItemsPerOrder"] = g["Quantity"].sum() / feats["Frequency"]

    # average gap between orders (customers with one order get their tenure as the gap)
    inv = hist.groupby(["CustomerID", "InvoiceNo"])["InvoiceDate"].min().reset_index()
    inv = inv.sort_values(["CustomerID", "InvoiceDate"])
    inv["gap"] = inv.groupby("CustomerID")["InvoiceDate"].diff().dt.days
    feats["AvgDaysBetweenOrders"] = inv.groupby("CustomerID")["gap"].mean()
    feats["AvgDaysBetweenOrders"] = feats["AvgDaysBetweenOrders"].fillna(feats["Tenure"])

    # recent activity: orders in last 30 and 90 days before cutoff
    for d in (30, 90):
        recent = hist[hist["InvoiceDate"] >= cutoff - pd.Timedelta(days=d)]
        feats[f"Orders_last{d}d"] = recent.groupby("CustomerID")["InvoiceNo"].nunique()
    feats = feats.fillna({"Orders_last30d": 0, "Orders_last90d": 0})

    # returns behaviour (cancellations before cutoff)
    c = cx[cx["InvoiceDate"] < cutoff]
    feats["Returns"] = c.groupby("CustomerID")["InvoiceNo"].nunique()
    feats["Returns"] = feats["Returns"].fillna(0)

    feats["IsUK"] = (g["Country"].agg(lambda s: s.mode()[0]) == "United Kingdom").astype(int)

    # label
    future = tx[(tx["InvoiceDate"] >= cutoff) & (tx["InvoiceDate"] < cutoff + horizon)]
    feats["BoughtNext60d"] = feats.index.isin(future["CustomerID"].unique()).astype(int)
    return feats

train = build_dataset(df, cancels, train_cutoff)
test = build_dataset(df, cancels, test_cutoff)
print("Train:", train.shape, " positive rate:", f"{train['BoughtNext60d'].mean():.1%}")
print("Test: ", test.shape, " positive rate:", f"{test['BoughtNext60d'].mean():.1%}")
train.head()

# %% [markdown]
# ### The features (and the intuition behind each)
# | Feature | Intuition |
# |---|---|
# | Recency | Someone who bought last week is far likelier to buy again than someone gone for 6 months |
# | Frequency, Orders_last30d, Orders_last90d | Habit. Recent activity counts more than old activity |
# | Monetary, AvgOrderValue, AvgItemsPerOrder | Big/wholesale buyers restock regularly |
# | Tenure | How long the relationship has existed |
# | AvgDaysBetweenOrders | The customer's personal "rhythm". If they buy every 30 days, 60 days is plenty |
# | UniqueProducts | Breadth of interest in the catalogue |
# | Returns | Unhappy customers may leave |
# | IsUK | Home market vs international (shipping cost, habits) |
#
# **Class balance:** the positive rate differs between train and test because the test window covers Oct–Dec (Christmas peak). This is realistic seasonality, and it's one reason we evaluate with **ranking metrics** (ROC-AUC, PR-AUC) rather than plain accuracy.

# %%
FEATURES = [c for c in train.columns if c != "BoughtNext60d"]
X_train, y_train = train[FEATURES], train["BoughtNext60d"]
X_test, y_test = test[FEATURES], test["BoughtNext60d"]

# log-transform skewed money/count features (helps Logistic Regression; trees don't care)
skewed = ["Recency", "Frequency", "Monetary", "Tenure", "AvgOrderValue", "UniqueProducts",
          "AvgItemsPerOrder", "AvgDaysBetweenOrders", "Orders_last30d", "Orders_last90d", "Returns"]
def prep(X):
    X = X.copy()
    X[skewed] = np.log1p(X[skewed].clip(lower=0))
    return X
X_train_p, X_test_p = prep(X_train), prep(X_test)

# %% [markdown]
# ## 7. Models
#
# **Baseline first.** Before any ML, ask: how well does a simple rule do? Our rule: *"the more recently someone bought, the likelier they buy again"* (score = −Recency). If ML can't beat that, it isn't worth the complexity.
#
# Then three models, from simple to powerful:
#
# | Model | How it thinks | Pros | Cons |
# |---|---|---|---|
# | **Logistic Regression** | Weighted sum of features → squashed into a probability (0–1) | Simple, fast, coefficients are explainable | Only straight-line relationships |
# | **Random Forest** | Hundreds of decision trees, each on a random sample; they vote | Captures non-linear patterns, robust | Less transparent, bigger model |
# | **XGBoost** | Trees built one after another, each fixing the previous trees' mistakes (gradient boosting) | Usually the strongest on tabular data | More hyper-parameters, easier to overfit |
#
# ### Metrics (what each one answers)
# - **ROC-AUC**: if I pick one buyer and one non-buyer at random, how often does the model rank the buyer higher? 0.5 = coin flip, 1.0 = perfect.
# - **PR-AUC (average precision)**: focuses on the positive class, more honest when buyers are the minority.
# - **Precision**: of the customers we flagged, how many really bought? (wasted marketing spend)
# - **Recall**: of the customers who bought, how many did we catch?
# - **F1**: balance of precision and recall.
# - **Precision@Top20%**: if marketing can only contact the top 20% of the list, how many of them are real buyers? This is the most *business-relevant* number.

# %%
models = {
    "Logistic Regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=1000, class_weight="balanced")),
    "Random Forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=5, class_weight="balanced",
                                            n_jobs=-1, random_state=RANDOM_STATE),
    "XGBoost": XGBClassifier(n_estimators=400, learning_rate=0.03, max_depth=4, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="logloss", random_state=RANDOM_STATE,
                             scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum()),
}

def precision_at_top(y, scores, frac=0.2):
    n = int(len(scores) * frac)
    top = np.argsort(-scores)[:n]
    return y.values[top].mean()

results, probas = [], {}
baseline_score = -X_test["Recency"].values
probas["Baseline (recency rule)"] = baseline_score
results.append({"Model": "Baseline (recency rule)",
                "ROC-AUC": roc_auc_score(y_test, baseline_score),
                "PR-AUC": average_precision_score(y_test, baseline_score),
                "Precision": np.nan, "Recall": np.nan, "F1": np.nan,
                "Precision@Top20%": precision_at_top(y_test, baseline_score)})

for name, model in models.items():
    model.fit(X_train_p, y_train)
    p = model.predict_proba(X_test_p)[:, 1]
    pred = (p >= 0.5).astype(int)
    probas[name] = p
    results.append({"Model": name,
                    "ROC-AUC": roc_auc_score(y_test, p),
                    "PR-AUC": average_precision_score(y_test, p),
                    "Precision": precision_score(y_test, pred),
                    "Recall": recall_score(y_test, pred),
                    "F1": f1_score(y_test, pred),
                    "Precision@Top20%": precision_at_top(y_test, p)})

results_df = pd.DataFrame(results).set_index("Model").round(3)
print(f"Test positive rate (random targeting precision): {y_test.mean():.3f}")
results_df

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for name, p in probas.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_test, p):.3f})", ls="--" if "Baseline" in name else "-")
    pr, rc, _ = precision_recall_curve(y_test, p)
    axes[1].plot(rc, pr, label=name, ls="--" if "Baseline" in name else "-")
axes[0].plot([0, 1], [0, 1], c="grey", lw=0.8)
axes[0].set_title("ROC curve (test period)"); axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate"); axes[0].legend(fontsize=8)
axes[1].axhline(y_test.mean(), c="grey", lw=0.8, label="random")
axes[1].set_title("Precision–Recall curve"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
save(fig, "07_roc_pr"); plt.show()

# %% [markdown]
# ### How to read this
# - **In numbers:** about 48% of test customers bought again, so randomly contacting people gives ~48% precision. The recency rule's top 20% gets ~62%. The ML models' top 20% gets **~83%**. ROC-AUC goes from ~0.67 (rule) to ~0.74 (models).
# - All three models beat the recency rule, which means the extra features (habit, rhythm, recent orders) add real information.
# - ROC-AUC of 0.74 is "good, not magic". We only have transaction data: no website visits, emails or demographics. Being honest about that is better than chasing a suspiciously high score (a score of 0.95+ here would make you suspect leakage).
# - The gap between the models is usually **small**. On clean tabular data with good features, a simple model often gets close to a complex one. That is a mature finding to present: *feature engineering mattered more than the choice of algorithm.*
# - Pick the final model on **ROC-AUC / PR-AUC / Precision@Top20%**, not accuracy. If two models are close, prefer the simpler, more explainable one.

# %% [markdown]
# ### Confusion matrix of the best model
# Rows = what really happened, columns = what the model said (threshold 0.5).

# %%
best_name = results_df.drop(index="Baseline (recency rule)")["ROC-AUC"].idxmax()
best_model = models[best_name]
p_best = probas[best_name]
cm = confusion_matrix(y_test, (p_best >= 0.5).astype(int))
fig, ax = plt.subplots(figsize=(4.5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Pred: no", "Pred: yes"], yticklabels=["Actual: no", "Actual: yes"])
ax.set_title(f"{best_name} – confusion matrix")
save(fig, "08_confusion"); plt.show()
print("Best model by ROC-AUC:", best_name)

# %% [markdown]
# ### What drives the prediction?
# Feature importance tells us which signals the model relies on. For trees it measures how much each feature improves the splits. For Logistic Regression we look at the coefficients (on standardised features, so they're comparable; positive = raises the probability).

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
lr = models["Logistic Regression"][-1]
pd.Series(lr.coef_[0], index=FEATURES).sort_values().plot.barh(ax=axes[0], color="#457b9d")
axes[0].set_title("Logistic Regression coefficients")
pd.Series(models["Random Forest"].feature_importances_, index=FEATURES).sort_values().plot.barh(ax=axes[1], color="#2a9d8f")
axes[1].set_title("Random Forest importance")
pd.Series(models["XGBoost"].feature_importances_, index=FEATURES).sort_values().plot.barh(ax=axes[2], color="#e76f51")
axes[2].set_title("XGBoost importance")
plt.tight_layout(); save(fig, "09_importance"); plt.show()

# %% [markdown]
# **What the three charts agree on:** **Frequency** (how many orders so far) is the strongest signal, followed by **Monetary** and **recent activity** (Orders_last90d, Recency). In plain words: *customers with a buying habit keep buying*. When a model agrees with business common sense, stakeholders trust it more.
#
# **A trap to understand (interviewers love it):** in the Logistic Regression chart, Recency looks almost useless and AvgOrderValue is negative. That doesn't mean recency doesn't matter. Our features overlap heavily (Recency, Orders_last30d, Orders_last90d and Frequency all describe "how active is this person"). When features are correlated, they **share the credit** and individual coefficients become unstable. This is called **multicollinearity**. Lesson: read feature importance as "which group of signals matters", not as exact cause and effect.

# %% [markdown]
# ## 8. Putting it together: segments + predictions
# This is where the two halves of the project meet. We score every customer **today** (using all data up to the end) with the best model, and combine that with their segment.
#
# Note: we retrain the best model on the most recent labelled window (the test set) before scoring, because the freshest data reflects current behaviour best.

# %%
final_model = best_model
final_model.fit(X_test_p, y_test)  # retrain on the most recent labelled period

now_feats = build_dataset(df, cancels, end_date).drop(columns="BoughtNext60d")  # label is empty, we only want features
now_feats["P_buy_next60d"] = final_model.predict_proba(prep(now_feats[FEATURES]))[:, 1]
scored = now_feats.join(rfm["Segment"])

summary = (scored.groupby("Segment")
                 .agg(Customers=("P_buy_next60d", "size"),
                      Avg_probability=("P_buy_next60d", "mean"),
                      Median_spend=("Monetary", "median"))
                 .reindex(seg_order))
summary

# %%
fig, ax = plt.subplots(figsize=(9, 4))
sns.boxplot(data=scored, x="Segment", y="P_buy_next60d", order=seg_order, palette=palette, ax=ax)
ax.set_title("Predicted probability of buying in the next 60 days, by segment"); ax.set_xlabel("")
save(fig, "10_proba_by_segment"); plt.show()

# %% [markdown]
# **Reading this:** Champions have by far the highest chance of returning, Lost customers the lowest. That's a good sanity check: the unsupervised segments and the supervised model tell the same story without being told to.
#
# Notice that **At Risk** customers average a *higher* probability than New / Promising. "At Risk" doesn't mean "already gone": these are solid repeat buyers (median 4 orders, £1.3k) whose last order was ~2 months ago. Many will come back, some won't. **The segment can't tell you which ones. The model can.** That's the real reason to combine both methods.
#
# ### The action list: valuable customers who are slipping
# The most useful output for a marketing team: customers who **spent a lot in the past** but have a **low predicted chance** of coming back. These are worth a personal win-back offer.

# %%
high_value = scored["Monetary"] >= scored["Monetary"].quantile(0.75)
winback = (scored[high_value & (scored["P_buy_next60d"] < 0.5)]
           .sort_values("Monetary", ascending=False)
           [["Segment", "Recency", "Frequency", "Monetary", "P_buy_next60d"]])
print(f"{len(winback)} high-value customers with < 50% chance of returning")
winback.head(15)

# %%
scored.sort_values("P_buy_next60d", ascending=False).to_csv("customer_scores.csv")
results_df.to_csv("model_results.csv")
seg_profile.to_csv("segment_profile.csv")
print("Saved: customer_scores.csv, model_results.csv, segment_profile.csv and figures/")

# %% [markdown]
# ## 9. Conclusions
# 1. **Revenue is concentrated.** A small share of customers brings most of the money (Pareto).
# 2. **Four actionable segments.** Champions, New/Promising, At Risk, Lost, each with a clear marketing action.
# 3. **Repeat purchase is predictable.** All models clearly beat random targeting and the simple recency rule, tested honestly on a *future* period.
# 4. **Features beat algorithms.** The three models perform close to each other. Engineering good behavioural features mattered most.
# 5. **Actionable output.** A ranked customer list and a win-back list of high-value customers at risk.
#
# ## Limitations and next steps
# - One year of data from one shop: seasonality (Christmas) affects both windows differently.
# - No marketing, browsing or demographic data, only transactions.
# - Probability threshold 0.5 is arbitrary; in practice it is set by campaign budget (e.g. "contact top 20%").
# - Next steps: predict *how much* they'll spend (Customer Lifetime Value, e.g. BG/NBD + Gamma-Gamma models), tune hyper-parameters with time-series cross-validation, add product-category features, use SHAP for per-customer explanations.

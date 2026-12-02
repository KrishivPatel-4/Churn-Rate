#EDA of the data given using the merged file 

#=================================
from pathlib import Path
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from scipy.stats import gaussian_kde
#from xgboost import XGBClassifier, plot_importance
pd.set_option("display.max_columns", 120)
#=================================
base = Path.home() / "Desktop" / "Final Assignment" / "telecom"
client_path = base / "Client.csv"
record_path = base / "Record.csv"
merged_path=base / "Merged.csv"
client = pd.read_csv(client_path)
record = pd.read_csv(record_path)
df = pd.read_csv(merged_path)
#================================
#df = record.merge(client, on='Customer_ID', how='inner')
# df.to_csv("Merged.csv",index=False)
#================================
# missing_counts = df.isna().sum()
# print(missing_counts['callwait_Mean'])
# top_missing = missing_counts.sort_values(ascending=False).head(20)
# sns.barplot(x=top_missing.values, y=top_missing.index)
# plt.xlabel('Number of missing values')
# plt.title('Top 20 columns by number of missing values')
# plt.show()
#================================
#==================================Area analysis
# areas_col = "area"

# # Prepare data
# tmp = df.copy()
# tmp[areas_col] = tmp[areas_col].fillna("Unknown").astype(str)
# # ensure churn is numeric (1/0); treat non-numeric as 0
# tmp["churn"] = pd.to_numeric(tmp["churn"], errors="coerce").fillna(0).astype(int)

# group = (
#     tmp.groupby(areas_col)
#     .agg(total_customers=("churn", "size"), churns=("churn", "sum"))
#     .reset_index()
# )
# group["churn_rate_pct"] = group["churns"] / group["total_customers"] * 100

# # Sort for better readability (lowest -> highest so largest bars on top)
# group = group.sort_values("churn_rate_pct", ascending=True)

# # Figure size scaled with number of areas so names remain readable
# n_areas = len(group)
# fig_w = max(10, n_areas * 0.35)
# fig_h = max(6, n_areas * 0.35)
# plt.figure(figsize=(fig_w, fig_h), dpi=100)

# # Horizontal bar plot
# ax = sns.barplot(x="churn_rate_pct", y=areas_col, data=group, palette="crest")

# # Annotate each bar with "churns/total" and percent (percent also implicit in bar length)
# for p, (_, row) in zip(ax.patches, group.iterrows()):
#     x = p.get_width()
#     y = p.get_y() + p.get_height() / 2
#     label = f"{int(row['churns'])}/{int(row['total_customers'])}  ({row['churn_rate_pct']:.1f}%)"
#     ax.text(x + max(group["churn_rate_pct"].max() * 0.01, 0.2), y, label, va="center", fontsize=9)

# ax.set_xlabel("Churn rate (%)")
# ax.set_ylabel("Area")
# ax.set_title("Churn rate by Area (churns / total customers)")
# ax.set_xlim(0, max(group["churn_rate_pct"].max() * 1.15, 5))
# plt.tight_layout()
# plt.show()
#====================================================Heatmap 
cols = [
    'churn',
    'months',
    'rev_Mean',
    'mou_Mean',
    'change_mou',
    'change_rev',
    'eqpdays',
    'hnd_price',
    'totmrc_Mean'
]

plt.figure(figsize=(8,6))

sns.heatmap(
    df[cols].corr(),
    annot=True,
    cmap='coolwarm',
    center=0
)

plt.title("Correlation of Key Features")
plt.show()


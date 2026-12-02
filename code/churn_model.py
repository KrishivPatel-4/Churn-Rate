from pathlib import Path
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split,GridSearchCV,RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import gaussian_kde
from xgboost import XGBClassifier, plot_importance
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)
pd.set_option("display.max_columns", 120)
base = Path.home() / "Desktop" / "Final Assignment" / "telecom"
client_path = base / "Client.csv"
record_path = base / "Record.csv"
merged_path=base / "Merged.csv"
client = pd.read_csv(client_path)
record = pd.read_csv(record_path)
df = pd.read_csv(merged_path)
#=================================================================================================================================================================
# New feature: historical churn rate
#df['expected_churn_rate_uniqsubs'] = (df.groupby('uniqsubs')['churn'].transform('mean').mul(100).round().astype(int))
#df['many_subscriptions'] = (df['uniqsubs'] >= 4).astype(int)
# Keep original
#df['eqpdays_ge_300'] = (df['eqpdays'] >= 380).astype(int)
# Age buckets
#df['eqpdays_bucket'] = pd.cut(df['eqpdays'], bins=[-1,150,300,500,10000], labels=[0,1,2,3]).astype(int)
# Keep original
#df['months_peak_churn'] = df['months'].between(10,13).astype(int)
#df['expected_churn_rate_month'] = (df.groupby('months')['churn'].transform('mean').mul(100).round().astype(int))
# Missing indicator
#df['refurb_missing'] = df['refurb_new'].isna().astype(int)
# Fill missing
#df['ownrent_missing'] = df['ownrent'].isna().astype(int)
#df['marital_missing'] = df['marital'].isna().astype(int)
# Keep original
#df['cheap_phone'] = (df['hnd_price'] < 60).astype(int)
#df['hnd_price_bucket'] = pd.cut(df['hnd_price'], bins=[-1,60,120,250,10000], labels=[0,1,2,3]).astype(int)
# Binary encoding
# Keep original
#df['models_ge3'] = (df['models'] >= 3).astype(int)
# Optional
# Leave original numeric
#df['webcap_missing'] = df['hnd_webcap'].isna().astype(int)
#df['lor_missing'] = df['lor'].isna().astype(int)
#df['change_mou_missing'] = df['change_mou'].isna().astype(int)
#df['low_mou'] = (df['mou_Mean'] < 250).astype(int)
#df['mou_bucket'] = pd.cut(df['mou_Mean'], bins=[-1,250,600,1200,100000], labels=[0,1,2,3]).astype(int)
# df = df.assign(
#     old_phone_low_usage=((df['eqpdays'] >= 300) & (df['mou_Mean'] < 250)).astype(int),
#     old_phone_cheap_phone=((df['eqpdays'] >= 300) & (df['hnd_price'] < 60)).astype(int),
#     peak_month_old_phone=(df['months'].between(10,13) & (df['eqpdays'] >= 300)).astype(int),
#     lor_low_usage=((df['lor'] <= 2) & (df['mou_Mean'] < 250)).astype(int),
#     manysubs_oldphone=((df['uniqsubs'] >= 4) & (df['eqpdays'] >= 300)).astype(int)
# )

df['ownrent'] = df['ownrent'].fillna('Missing')
df['marital'] = df['marital'].fillna('Missing')
df['hnd_price'] = df['hnd_price'].fillna(df['hnd_price'].median())
df['asl_flag'] = df['asl_flag'].map({'Y':1,'N':0})
df['hnd_webcap'] = df['hnd_webcap'].fillna('Missing')
df['lor_low'] = (df['lor'] <= 2).astype(int)
df['lor'] = df['lor'].fillna(-1)
df['dualband'] = df['dualband'].fillna('Missing')
df['large_usage_drop'] = (df['change_mou'] < -20).astype(int)
df['change_mou'] = df['change_mou'].fillna(df['change_mou'].median())
df['mou_Mean'] = df['mou_Mean'].fillna(df['mou_Mean'].median())
df['refurb_new'] = df['refurb_new'].fillna('Missing')

#=================================================================================================================================================================
# # Pairplot with log-transformed skewed variables
# plot_df = df[[
#     'months',
#     'rev_Mean',
#     'mou_Mean',
#     'totmrc_Mean',
#     'eqpdays',
#     'churn'
# ]].dropna().copy()

# # Log-transform highly skewed positive variables
# plot_df['log_rev_Mean'] = np.log1p(plot_df['rev_Mean'])
# plot_df['log_mou_Mean'] = np.log1p(plot_df['mou_Mean'])
# plot_df['log_totmrc_Mean'] = np.log1p(plot_df['totmrc_Mean'])
# plot_df['log_eqpdays'] = np.log1p(plot_df['eqpdays'])

# plot_df['churn_label'] = plot_df['churn'].map({
#     0: 'stayed',
#     1: 'churned'
# })

# pair_cols = [
#     'months',
#     'log_rev_Mean',
#     'log_mou_Mean',
#     'log_totmrc_Mean',
#     'log_eqpdays',
#     'churn_label'
# ]

# pair_sample = plot_df[pair_cols].sample(n=5000, random_state=42)

# sns.pairplot(
#     pair_sample,
#     hue='churn_label',
#     corner=True,
#     diag_kind='kde',
# )

# plt.suptitle('Pairwise view of tenure, revenue, usage, equipment age, and churn', y=1.02)
# plt.show()
#=================================================================================================================================================================
df_clean = df.drop(columns=['Customer_ID','creditcd','ethnic','numbcars','roam_Mean','truck','rv','peak_vce_Mean','peak_dat_Mean','mou_peav_Mean','mou_pead_Mean'])
object_cols = df_clean.select_dtypes(include=['object', 'string']).columns.tolist()
for col in object_cols:
    encoder = LabelEncoder()
    # Explicitly convert to string to ensure stable label encoding
    df_clean[col] = encoder.fit_transform(df_clean[col].astype(str))
#=================================================================================================================================================================
X = df_clean.drop('churn', axis=1)
y = df_clean['churn']
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)
best_params = {
    'subsample': 0.8, 
    'n_estimators': 500, 
    'min_child_weight': 3, 
    'max_depth': 6, 
    'learning_rate': 0.03, 
    'gamma': 0.3, 
    'colsample_bytree': 0.8,
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'random_state': 42
}
model = XGBClassifier(**best_params)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_auc = cross_val_score(model, X_train, y_train, cv=skf, scoring='roc_auc')
cv_acc = cross_val_score(model, X_train, y_train, cv=skf, scoring='accuracy')
print(f"5-fold CV AUC: {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
print(f"5-fold CV Accuracy: {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]
#=================================================================================================================================================================
monthly_churn_rate = df['churn'].mean()
profit_margin_percentage = 0.70 
df['ARPU'] = df['rev_Mean']
df['CLV'] = (df['ARPU'] * profit_margin_percentage) / monthly_churn_rate
high_risk_clv = df[df['large_usage_drop'] == 1]['CLV'].mean()
baseline_clv = df['CLV'].mean()
print(f"Global Average CLV: ${baseline_clv:.2f}")
print(f"High-Risk Dropping-Usage Cohort CLV: ${high_risk_clv:.2f}")
#=================================================================================================================================================================
#CLV
customers = 100000
current_churn = 0.50
predicted_churn = 0.46
CLV = 82.93     # dollars
saved_customers = customers * (current_churn - predicted_churn)
revenue_saved = saved_customers * CLV
print(revenue_saved)
#=================================================================================================================================================================
# Accuracy on the held-out test set
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.4f}')
# Confusion matrix: rows = actual class, columns = predicted class
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=['stay', 'churn'],
            yticklabels=['stay', 'churn'])
plt.title('Confusion matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()
plot_importance(model, max_num_features=15, importance_type='gain')
plt.title('Feature importance (gain)')
plt.tight_layout()
plt.show()
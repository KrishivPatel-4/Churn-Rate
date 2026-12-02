# Telecom Customer Churn Prediction

Final assignment for **GCI World 2026 April** (Matsuo-Iwasawa Lab, The University of Tokyo).
The goal is to predict which telecom subscribers are likely to churn, so retention offers can be targeted at high-risk customers instead of everyone.

**Author:** Krishiv Patel

## Business problem
Acquiring a new customer costs several times more than retaining one. Broad retention discounts are expensive, so the proposal is to score every customer with a churn probability and spend incentives only on the riskiest (and most valuable) accounts.

## Dataset
- Telecom customer data: `Client.csv` (demographics, household) and `Record.csv` (usage, billing, handset), joined on `Customer_ID`.
- About 100,000 customers, 100 columns, target `churn` (roughly 50/50 because the sample is balanced).

## Approach
1. **EDA** (`src/churn_eda.py`, `notes/eda_findings.txt`): churn vs. equipment age, handset price, tenure, number of subscriptions, usage change, region.
2. **Feature preparation** (`src/churn_model.py`): missing-value handling (`'Missing'` category, median fill), engineered flags (`lor_low`, `large_usage_drop`), label encoding, removal of sparse or weak columns.
3. **Model**: XGBoost (500 trees, depth 6, learning rate 0.03, subsample/colsample 0.8), stratified 70/30 split, 5-fold stratified CV.
4. **Business layer**: CLV = (ARPU x 0.70 margin) / churn rate, then estimated revenue saved from a reduction in churn.

## Key findings
- Higher churn with **older equipment** (`eqpdays` > ~300), **cheaper handsets** (`hnd_price` < 60), **tenure around 10-13 months**, **more unique subscriptions**, and **falling usage** (`change_mou`).
- Missing `refurb_new`, `hnd_webcap` and `lor` values are themselves associated with higher churn.
- Top features by gain: `refurb_new`, `eqpdays`, `months`, `hnd_price`, `hnd_webcap`, `mou_Mean`.

## Results

| Metric (5-fold CV, train split) | Value |
|---|---|
| ROC AUC | 0.695 +/- 0.001 |
| Accuracy | 0.641 +/- 0.002 |

Held-out confusion matrix (30,000 customers):

| | Predicted stay | Predicted churn |
|---|---|---|
| **Actual stay** | 9,566 | 5,565 |
| **Actual churn** | 5,219 | 9,650 |

## Limitations
- The sample is balanced to about 50% churn, whereas real monthly churn in this carrier is far lower (about 1.8% in the original study). Any CLV computed from the sample churn rate (`CLV = margin / churn`) is therefore not representative of real customer value, and the revenue-saved figure is illustrative only.
- Moderate predictive power (AUC about 0.70); the model ranks risk but is not a precise classifier.
- The 70% gross margin is an assumption taken from public telecom benchmarks.

## Repository structure
```
.
├── README.md
├── requirements.txt
├── data/                 # place CSVs here (git-ignored)
├── src/
│   ├── churn_eda.py      # correlation heatmap and EDA plots
│   └── churn_model.py    # features, XGBoost, CV, CLV, plots
├── notebooks/            # submitted notebook
├── notes/                # EDA notes, feature grouping
├── reports/              # final slides (PDF)
└── figures/              # exported images
```

## How to run
```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# put Client.csv and Record.csv in data/, then build the merged file once:
python -c "import pandas as pd; r=pd.read_csv('data/Record.csv'); c=pd.read_csv('data/Client.csv'); r.merge(c,on='Customer_ID').to_csv('data/Merged.csv',index=False)"

python src/churn_model.py
```

## References
- Neslin, Gupta, Kamakura, Lu & Mason (2006), *Defection Detection: Measuring and Understanding the Predictive Accuracy of Customer Churn Models*, Journal of Marketing Research, 43(2), 204-211.
- Full list of sources is in the submitted slides under `reports/`.

## License
Add a license of your choice (e.g. MIT) if you want others to reuse the code. The dataset is not covered by it.

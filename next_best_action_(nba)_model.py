# -*- coding: utf-8 -*-
Next Best Action (NBA) model.ipynb

"""
NBA Pipeline: Stage-1 Classification Engine + Stage-2 Dummy Recommendation Engine
Saves:
 - /mnt/data/trained_model.pkl
 - /mnt/data/nba_report_summary.txt
 - /mnt/data/recommendations_dummy.csv
 - /mnt/data/roc_curve.png
 - /mnt/data/confusion_matrix.png
 - /mnt/data/feature_importance.csv
 - /mnt/data/NBA_presentation.pptx  (optional, requires python-pptx)
Usage:
 - Place your dataset as data_merged.csv (preferred) or data.xlsx in the same folder.
 - python nba_pipeline.py
"""

import os, sys, pickle
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, roc_auc_score, roc_curve,
                             confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score)

import matplotlib.pyplot as plt
plt.switch_backend('Agg')

# Optional XGBoost import
try:
    from xgboost import XGBClassifier
    have_xgb = True
except Exception:
    have_xgb = False

# Optional PPTX
try:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    have_pptx = True
except Exception:
    have_pptx = False

OUTDIR = os.path.join(os.getcwd(), 'nba_outputs')
os.makedirs(OUTDIR, exist_ok=True)

def load_data():
    # Load CSV or Excel if present; otherwise build a synthetic demo dataset
    csv_path = 'data_merged.csv'
    xlsx_path = 'data.xlsx'
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        print(f"Loaded {csv_path}")
    elif os.path.exists(xlsx_path):
        df = pd.read_excel(xlsx_path)
        print(f"Loaded {xlsx_path}")
    else:
        print("No data_merged.csv or data.xlsx found — generating synthetic demo dataset.")
        np.random.seed(42)
        n = 1200
        age = np.random.randint(16,80,size=n)
        income = np.exp(np.random.normal(12,2,size=n)).round(2)
        years = np.random.choice([1,2,3,4,5,8,10,14,20,25], size=n, p=[0.05,0.05,0.05,0.1,0.2,0.1,0.15,0.2,0.03,0.07])
        debit_tx = np.random.poisson(lam=50,size=n)
        credit_tx = np.random.poisson(lam=30,size=n)
        total_debit_amount = (income * np.random.uniform(0.5,6,size=n)).round(2)
        total_credit_amount = (income * np.random.uniform(0.2,4,size=n)).round(2)
        total_tx = debit_tx + credit_tx
        Status = np.random.choice([0,1,2,3], size=n, p=[0.4,0.2,0.3,0.1])
        CUS_Gender_MALE = np.random.binomial(1,0.55,size=n)
        d_s1 = (debit_tx * np.random.dirichlet([2,2,1], size=n)[:,0]).astype(int)
        d_s2 = (debit_tx * np.random.dirichlet([2,2,1], size=n)[:,1]).astype(int)
        d_s3 = debit_tx - d_s1 - d_s2
        c_s1 = (credit_tx * np.random.dirichlet([1,2,1], size=n)[:,0]).astype(int)
        c_s2 = (credit_tx * np.random.dirichlet([1,2,1], size=n)[:,1]).astype(int)
        c_s3 = credit_tx - c_s1 - c_s2
        churn_prob = (
            0.25*(income < np.percentile(income,40)).astype(float) +
            0.3*(total_tx < np.percentile(total_tx,40)).astype(float) +
            0.2*(years <= 2).astype(float) +
            0.15*(CUS_Gender_MALE==0).astype(float) +
            0.1*(Status==3).astype(float)
        )
        churn_prob = np.clip(churn_prob, 0.02, 0.9)
        is_churn = np.random.binomial(1, churn_prob)
        df = pd.DataFrame({
            'AGE': age,
            'CUS_Month_Income': income,
            'YEARS_WITH_US': years,
            'total_debit_amount': total_debit_amount,
            'total_debit_transactions': debit_tx,
            'total_credit_amount': total_credit_amount,
            'total_credit_transactions': credit_tx,
            'total_transactions': total_tx,
            'Status': Status,
            'CUS_Gender_MALE': CUS_Gender_MALE,
            '# total debit transactions for S1': d_s1,
            '# total debit transactions for S2': d_s2,
            '# total debit transactions for S3': d_s3,
            '# total credit transactions for S1': c_s1,
            '# total credit transactions for S2': c_s2,
            '# total credit transactions for S3': c_s3,
            'is_churn': is_churn
        })
        df.to_csv(os.path.join(OUTDIR,'data_merged_demo.csv'), index=False)
        print(f"Synthetic demo dataset saved to {os.path.join(OUTDIR,'data_merged_demo.csv')}")
    return df

def preprocess_and_split(df, target_col='is_churn'):
    # Ensure target exists
    if target_col not in df.columns:
        # as fallback, create a proxy target (rare)
        print(f"Target '{target_col}' not found. Creating a proxy churn target.")
        df[target_col] = (df['total_transactions'] < df['total_transactions'].median()).astype(int)

    # Select features used (tweak if your real file has different column names)
    features = ['AGE','CUS_Month_Income','YEARS_WITH_US',
                'total_debit_amount','total_debit_transactions',
                'total_credit_amount','total_credit_transactions',
                'total_transactions','Status','CUS_Gender_MALE']

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}. Please rename columns or update features list in script.")

    X = df[features].copy()
    y = df[target_col].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    return X_train, X_test, y_train, y_test

def build_preprocessor(numeric_cols, categorical_cols):
    num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    cat_pipe = Pipeline([('ohe', OneHotEncoder(handle_unknown='ignore'))])
    pre = ColumnTransformer([('num', num_pipe, numeric_cols), ('cat', cat_pipe, categorical_cols)])
    return pre

def train_and_select(X_train, X_test, y_train, y_test, pre):
    results = {}
    # Logistic Regression
    lr = Pipeline([('pre', pre), ('clf', LogisticRegression(max_iter=1000))])
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    y_prob_lr = lr.predict_proba(X_test)[:,1]
    results['logistic'] = (lr, evaluate(y_test, y_pred_lr, y_prob_lr))

    # Random Forest
    rf = Pipeline([('pre', pre), ('clf', RandomForestClassifier(n_estimators=200, random_state=42))])
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    y_prob_rf = rf.predict_proba(X_test)[:,1]
    results['random_forest'] = (rf, evaluate(y_test, y_pred_rf, y_prob_rf))

    # XGBoost (optional)
    if have_xgb:
        xgb = Pipeline([('pre', pre), ('clf', XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42))])
        xgb.fit(X_train, y_train)
        y_pred_xgb = xgb.predict(X_test)
        y_prob_xgb = xgb.predict_proba(X_test)[:,1]
        results['xgboost'] = (xgb, evaluate(y_test, y_pred_xgb, y_prob_xgb))

    # Select best by ROC-AUC
    best_name, best_obj = None, None
    best_auc = -1
    for name, (model, metrics) in results.items():
        if metrics['roc_auc'] > best_auc:
            best_auc = metrics['roc_auc']
            best_name = name
            best_obj = (model, metrics)
    return results, best_name, best_obj

def evaluate(y_true, y_pred, y_prob):
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1': f1_score(y_true, y_pred, zero_division=0),
        'roc_auc': roc_auc_score(y_true, y_prob)
    }

def save_report(df, results, best_name, best_metrics, X_test, y_test):
    path = os.path.join(OUTDIR, 'nba_report_summary.txt')
    with open(path,'w') as f:
        f.write("Next Best Action - Model Report\n")
        f.write("="*50+"\n")
        f.write(f"Dataset rows: {len(df)}\n")
        f.write("\nModel metrics (evaluated on test set):\n")
        for name, (model, metrics) in results.items():
            f.write(f"\nModel: {name}\n")
            for k,v in metrics.items():
                f.write(f"  {k}: {v:.4f}\n")
        f.write("\nSelected best model: {}\n".format(best_name))
        f.write("Best model metrics:\n")
        for k,v in best_metrics.items():
            f.write(f"  {k}: {v:.4f}\n")
    print(f"Report saved to: {path}")
    return path

def save_roc_confusion(best_model, X_test, y_test):
    probs = best_model.predict_proba(X_test)[:,1]
    fpr, tpr, thr = roc_curve(y_test, probs)
    auc = roc_auc_score(y_test, probs)
    plt.figure(figsize=(6,4))
    plt.plot(fpr,tpr,label=f'ROC AUC = {auc:.3f}')
    plt.plot([0,1],[0,1],'k--',alpha=0.4)
    plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('ROC Curve - Best Model')
    plt.legend(loc='lower right')
    roc_path = os.path.join(OUTDIR,'roc_curve.png')
    plt.tight_layout(); plt.savefig(roc_path); plt.close()
    # Confusion matrix
    preds = best_model.predict(X_test)
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(4,3))
    plt.imshow(cm, cmap='Blues')
    plt.title('Confusion Matrix')
    plt.colorbar()
    plt.xticks([0,1]); plt.yticks([0,1])
    plt.xlabel('Predicted'); plt.ylabel('Actual')
    for (i,j),val in __import__('numpy').ndenumerate(cm):
        plt.text(j,i,str(val),ha='center',va='center',color='black')
    cm_path = os.path.join(OUTDIR,'confusion_matrix.png')
    plt.tight_layout(); plt.savefig(cm_path); plt.close()
    return roc_path, cm_path

def save_feature_importance(best_model, preprocessor):
    # Extract names
    num_cols = preprocessor.transformers_[0][2]
    cat_pipe = preprocessor.transformers_[1][1]
    cat_cols = preprocessor.transformers_[1][2]
    try:
        ohe = cat_pipe.named_steps['ohe']
        cat_names = ohe.get_feature_names_out(cat_cols).tolist()
    except Exception:
        cat_names = []
    names = list(num_cols) + list(cat_names)

    fi_path = os.path.join(OUTDIR,'feature_importance.csv')
    try:
        if hasattr(best_model.named_steps['clf'], 'feature_importances_'):
            imp = best_model.named_steps['clf'].feature_importances_
            df_fi = pd.Series(imp, index=names).sort_values(ascending=False)
            df_fi.to_csv(fi_path, header=['importance'])
        else:
            # fallback coefficients
            coef = best_model.named_steps['clf'].coef_[0]
            df_fi = pd.Series(coef, index=names).sort_values(key=abs, ascending=False)
            df_fi.to_csv(fi_path, header=['coefficient'])
        print(f"Feature importance saved to {fi_path}")
    except Exception as e:
        print("Could not compute feature importance:", e)
    return fi_path

def build_recommendations_dataframe(best_model, X_test):
    # Predict churn prob & label
    probs = best_model.predict_proba(X_test)[:,1]
    pred_churn = (probs > 0.5).astype(int)
    rec_rows = []
    Xr = X_test.copy().reset_index(drop=True)
    Xr['pred_proba'] = probs
    Xr['pred_churn'] = pred_churn
    Xr['Customer_ID'] = range(1, len(Xr)+1)
    # Simple rule-based segments
    def assign_segment(row):
        if row['total_transactions'] <= 10:
            return 'Dormant_Account'
        if row['CUS_Month_Income'] < X_test['CUS_Month_Income'].quantile(0.30):
            return 'Low_Income'
        if row['total_credit_transactions'] > row['total_debit_transactions'] * 3:
            return 'High_Credit_Usage'
        if row['CUS_Month_Income'] > X_test['CUS_Month_Income'].quantile(0.90) and row['total_transactions'] < X_test['total_transactions'].quantile(0.30):
            return 'High_Value_At_Risk'
        return 'Low_Engagement'

    for _, r in Xr.iterrows():
        if r['pred_churn'] == 1:
            seg = assign_segment(r)
            if seg == 'Dormant_Account':
                prod = 'Reactivation Bonus + Fee Waiver'
                conv = 0.45
            elif seg == 'Low_Income':
                prod = 'Cashback Debit Card + Budget Plan'
                conv = 0.42
            elif seg == 'High_Credit_Usage':
                prod = 'Debt Restructuring Offer'
                conv = 0.55
            elif seg == 'High_Value_At_Risk':
                prod = 'Premium Relationship Manager + Loyalty'
                conv = 0.7
            else:
                prod = 'Personalized Offers via App'
                conv = 0.40
            rec_rows.append({
                'Customer_ID': int(r['Customer_ID']),
                'Churn_Segment': seg,
                'Recommended_Product': prod,
                'Expected_Conversion_Rate': conv,
                'predicted_churn_probability': float(r['pred_proba'])
            })
    rec_df = pd.DataFrame(rec_rows)
    rec_path = os.path.join(OUTDIR, 'recommendations_dummy.csv')
    rec_df.to_csv(rec_path, index=False)
    print(f"Recommendations saved to {rec_path} ({len(rec_df)} rows)")
    return rec_path, rec_df

def save_model(best_model):
    model_path = os.path.join(OUTDIR,'trained_model.pkl')
    with open(model_path,'wb') as f:
        pickle.dump(best_model, f)
    print(f"Trained model saved to {model_path}")
    return model_path

def create_pptx(report_path, roc_path, cm_path, fi_path, rec_path):
    if not have_pptx:
        print("python-pptx not installed; skipping PPTX creation. Install 'python-pptx' to enable.")
        return None
    prs = Presentation()
    # Title slide
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Next Best Action (NBA) — Standard Bank"
    slide.placeholders[1].text = "Stage 1: Classification | Stage 2: Recommendation Engine\nAuto-generated summary"

    # Slide: Summary metrics (read report)
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Model Summary"
    tx = slide.shapes.placeholders[1].text_frame
    with open(report_path,'r') as f:
        lines = f.readlines()[:20]
    for ln in lines:
        p = tx.add_paragraph()
        p.text = ln.strip()
        p.level = 0

    # Slide: ROC image
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "ROC Curve"
    slide.shapes.add_picture(roc_path, Inches(1), Inches(1.5), width=Inches(8))

    # Slide: Confusion matrix
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Confusion Matrix"
    slide.shapes.add_picture(cm_path, Inches(1), Inches(1.5), width=Inches(6))

    # Slide: Recommendations sample
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Sample Recommendations"
    tx = slide.shapes.placeholders[1].text_frame
    df_rec = pd.read_csv(rec_path)
    sample = df_rec.head(6).to_dict(orient='records')
    for r in sample:
        p = tx.add_paragraph()
        p.text = f"ID {r['Customer_ID']} | {r['Churn_Segment']} -> {r['Recommended_Product']} (exp conv {r['Expected_Conversion_Rate']})"
        p.level = 0

    pptx_path = os.path.join(OUTDIR, 'NBA_presentation.pptx')
    prs.save(pptx_path)
    print(f"PPTX saved to {pptx_path}")
    return pptx_path

def main():
    df = load_data()
    X_train, X_test, y_train, y_test = preprocess_and_split(df)
    numeric_cols = ['AGE','CUS_Month_Income','YEARS_WITH_US','total_debit_amount','total_debit_transactions',
                    'total_credit_amount','total_credit_transactions','total_transactions']
    categorical_cols = ['Status']
    pre = build_preprocessor(numeric_cols, categorical_cols)
    results, best_name, (best_model, best_metrics) = train_and_select(X_train, X_test, y_train, y_test, pre)

    report_path = save_report(df, results, best_name, best_metrics, X_test, y_test)

    roc_path, cm_path = save_roc_confusion(best_model, X_test, y_test)
    fi_path = save_feature_importance(best_model, pre)
    model_path = save_model(best_model)
    rec_path, rec_df = build_recommendations_dataframe(best_model, X_test)
    pptx = None
    if have_pptx:
        pptx = create_pptx(report_path, roc_path, cm_path, fi_path, rec_path)

    print("\nOutputs written to folder:", OUTDIR)
    print("Files: ")
    for p in [model_path, report_path, roc_path, cm_path, fi_path, rec_path, pptx]:
        if p:
            print(" -", p)

if __name__ == '__main__':
    main()


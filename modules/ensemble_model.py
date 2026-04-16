import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import precision_score, recall_score

def train_ensemble_models(fused_df, models_dir="models"):
    feature_cols = [col for col in fused_df.columns if col not in ['user_id', 'label']]
    X = fused_df[feature_cols].copy()
    y = fused_df['label'].copy()
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    
    # 1. Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    joblib.dump(rf, os.path.join(models_dir, "rf.pkl"))
    
    # 2. Gradient Boosting
    gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb.fit(X_train, y_train)
    joblib.dump(gb, os.path.join(models_dir, "gb.pkl"))
    
    # 3. XGBoost
    xgb = XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric='logloss', random_state=42)
    xgb.fit(X_train, y_train)
    joblib.dump(xgb, os.path.join(models_dir, "xgb.pkl"))
    
    # Enable threshold tuning
    # Weights: RF=0.35, GB=0.35, XGB=0.30
    rf_probs = rf.predict_proba(X_test)[:, 1]
    gb_probs = gb.predict_proba(X_test)[:, 1]
    xgb_probs = xgb.predict_proba(X_test)[:, 1]
    
    ensemble_probs = (0.35 * rf_probs) + (0.35 * gb_probs) + (0.30 * xgb_probs)
    
    best_tau = 0.5
    max_f2 = -1
    
    for tau in np.arange(0.1, 0.91, 0.01):
        preds = (ensemble_probs >= tau).astype(int)
        precision = precision_score(y_test, preds, zero_division=0)
        recall = recall_score(y_test, preds, zero_division=0)
        
        if precision + recall == 0:
            f2 = 0
        else:
            f2 = (5 * precision * recall) / (4 * precision + recall)
            
        if f2 > max_f2:
            max_f2 = f2
            best_tau = tau
            
    print(f"Best Tau: {best_tau:.2f}, F2-Score: {max_f2:.4f}")
    joblib.dump(best_tau, os.path.join(models_dir, "threshold.pkl"))
    
    # Save ensemble probs on full dataset for analysis later
    X_full = fused_df[feature_cols].copy()
    all_rf_probs = rf.predict_proba(X_full)[:, 1]
    all_gb_probs = gb.predict_proba(X_full)[:, 1]
    all_xgb_probs = xgb.predict_proba(X_full)[:, 1]
    all_probs = (0.35 * all_rf_probs) + (0.35 * all_gb_probs) + (0.30 * all_xgb_probs)
    
    fused_df['ensemble_prob'] = all_probs
    fused_df.to_csv(os.path.join("data", "fused_features_with_probs.csv"), index=False)
    
    return best_tau

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

def train_isolation_forest(cert_df, models_dir="models"):
    feature_cols = [
        'login_frequency', 'session_duration_avg', 'after_hours_ratio',
        'weekend_usage_ratio', 'distinct_workstations', 'file_access_count',
        'file_transfer_size_mb', 'usb_usage_count', 'email_sent_count',
        'failed_login_attempts', 'after_hours_file_access', 'data_exfil_score',
        'privilege_escalation_attempts', 'behavioral_entropy'
    ]
    
    X = cert_df[feature_cols].copy()
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    
    clf = IsolationForest(contamination=0.05, random_state=42)
    clf.fit(X_scaled)
    
    joblib.dump(clf, os.path.join(models_dir, "isolation_forest.pkl"))
    
    return clf

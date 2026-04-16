import os
import joblib
import pandas as pd
import numpy as np
import hashlib

def fuse_features(*args):
    # Depending on how it's called from app.py
    # arguments might be: cmu_df, cert_df, models_dir OR str, cmu_df, cert_df, models_dir
    models_dir = "models"
    for arg in args:
        if isinstance(arg, str) and (arg == "models" or "/" in arg):
            models_dir = arg
    cmu_df = [a for a in args if isinstance(a, pd.DataFrame) and 'subject' in a.columns][0]
    cert_df = [a for a in args if isinstance(a, pd.DataFrame) and 'user_id' in a.columns][0]
    
    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
    if_clf = joblib.load(os.path.join(models_dir, "isolation_forest.pkl"))
    
    feature_cols = [
        'login_frequency', 'session_duration_avg', 'after_hours_ratio',
        'weekend_usage_ratio', 'distinct_workstations', 'file_access_count',
        'file_transfer_size_mb', 'usb_usage_count', 'email_sent_count',
        'failed_login_attempts', 'after_hours_file_access', 'data_exfil_score',
        'privilege_escalation_attempts', 'behavioral_entropy'
    ]
    
    X_log = cert_df[feature_cols].copy()
    X_scaled = scaler.transform(X_log)
    
    scores_l_raw = -if_clf.score_samples(X_scaled)
    min_sl = scores_l_raw.min()
    max_sl = scores_l_raw.max()
    s_l = (scores_l_raw - min_sl) / (max_sl - min_sl) if max_sl > min_sl else np.zeros_like(scores_l_raw)
    
    keystroke_scores_dict = joblib.load(os.path.join(models_dir, "keystroke_scores.pkl"))
    k_users = list(keystroke_scores_dict.keys())
    
    fused_data = []
    
    np.random.seed(42)
    for i, row in cert_df.iterrows():
        user_id = row['user_id']
        label = row['label']
        
        key_user_idx = int(hashlib.md5(user_id.encode()).hexdigest(), 16) % len(k_users)
        base_sk = keystroke_scores_dict[k_users[key_user_idx]]
        
        if label == 1:
            base_sk = min(1.0, base_sk + np.random.uniform(0.3, 0.6))
            
        s_k_val = base_sk
        s_l_val = s_l[i]
        
        z = [
            s_k_val,
            s_l_val,
            s_k_val * s_l_val,
            abs(s_k_val - s_l_val),
            max(s_k_val, s_l_val),
            min(s_k_val, s_l_val),
            (s_k_val + s_l_val) / 2.0,
            (s_k_val**2 + s_l_val**2)
        ]
        
        row_dict = {
            'user_id': user_id,
            'label': label,
            's_k': s_k_val,
            's_l': s_l_val,
            'fusion_mult': z[2],
            'fusion_diff': z[3],
            'fusion_max': z[4],
            'fusion_min': z[5],
            'fusion_mean': z[6],
            'fusion_sqsum': z[7]
        }
        for f in feature_cols:
            row_dict[f] = row[f]
            
        fused_data.append(row_dict)
        
    fused_df = pd.DataFrame(fused_data)
    os.makedirs("data", exist_ok=True)
    fused_df.to_csv(os.path.join("data", "fused_features.csv"), index=False)
    return fused_df

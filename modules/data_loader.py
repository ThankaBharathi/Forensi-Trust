import pandas as pd
import numpy as np
import requests
import io
import os

def get_cmu_keystroke_data(data_dir="data"):
    csv_path = os.path.join(data_dir, "cmu_keystroke.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    url = "http://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        df = pd.read_csv(io.StringIO(response.text))
        df.to_csv(csv_path, index=False)
        return df
    except Exception as e:
        print(f"Failed to download CMU dataset: {e}. Generating synthetic data...")
        np.random.seed(42)
        users = [f"s{str(i).zfill(3)}" for i in range(1, 52)]
        data = []
        feature_cols = [f"F{i}" for i in range(1, 35)]
        for user in users:
            for session in range(1, 401):
                row = {'subject': user, 'sessionIndex': session, 'rep': (session % 50) + 1}
                for f in range(1, 35):
                    if f % 2 == 1:
                        val = np.random.normal(0.080, 0.015) 
                    else:
                        val = np.random.normal(0.100, 0.020)
                    row[f'F{f}'] = max(0.01, val)
                data.append(row)
        df_synthetic = pd.DataFrame(data)
        df_synthetic.to_csv(csv_path, index=False)
        return df_synthetic

def get_cert_simulated_data(data_dir="data"):
    csv_path = os.path.join(data_dir, "cert_simulated.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    
    np.random.seed(42)
    n_users = 2000
    n_insiders = 99
    
    users = [f"U{str(i).zfill(4)}" for i in range(1, n_users + 1)]
    labels = np.zeros(n_users, dtype=int)
    insider_indices = np.random.choice(n_users, n_insiders, replace=False)
    labels[insider_indices] = 1
    
    data = []
    for i, user in enumerate(users):
        is_insider = labels[i] == 1
        
        login_frequency = np.random.poisson(20 if not is_insider else 25)
        session_duration_avg = np.random.normal(8 if not is_insider else 9, 1.5)
        after_hours_ratio = np.random.beta(2, 10 if not is_insider else 5)
        weekend_usage_ratio = np.random.beta(1, 15 if not is_insider else 7)
        distinct_workstations = np.random.poisson(1 if not is_insider else 3)
        file_access_count = np.random.poisson(50 if not is_insider else 150)
        file_transfer_size_mb = np.random.exponential(10 if not is_insider else 100)
        usb_usage_count = np.random.poisson(0.5 if not is_insider else 5)
        email_sent_count = np.random.poisson(30 if not is_insider else 40)
        failed_login_attempts = np.random.poisson(0.1 if not is_insider else 2)
        after_hours_file_access = np.random.poisson(2 if not is_insider else 15)
        data_exfil_score = np.random.normal(0.1 if not is_insider else 0.8, 0.1)
        privilege_escalation_attempts = np.random.poisson(0 if not is_insider else 1)
        behavioral_entropy = np.random.normal(1.5 if not is_insider else 3.0, 0.5)
        
        row = {
            'user_id': user,
            'label': 1 if is_insider else 0,
            'login_frequency': max(0, login_frequency),
            'session_duration_avg': max(0.1, session_duration_avg),
            'after_hours_ratio': np.clip(after_hours_ratio, 0, 1),
            'weekend_usage_ratio': np.clip(weekend_usage_ratio, 0, 1),
            'distinct_workstations': max(1, distinct_workstations),
            'file_access_count': max(0, file_access_count),
            'file_transfer_size_mb': max(0, file_transfer_size_mb),
            'usb_usage_count': max(0, usb_usage_count),
            'email_sent_count': max(0, email_sent_count),
            'failed_login_attempts': max(0, failed_login_attempts),
            'after_hours_file_access': max(0, after_hours_file_access),
            'data_exfil_score': max(0, data_exfil_score),
            'privilege_escalation_attempts': max(0, privilege_escalation_attempts),
            'behavioral_entropy': max(0, behavioral_entropy)
        }
        data.append(row)
        
    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False)
    return df

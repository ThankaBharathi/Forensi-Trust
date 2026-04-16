import os
import joblib
import pandas as pd
import numpy as np
from sklearn.svm import OneClassSVM

def train_ocsvm_models(cmu_df, models_dir="models"):
    users = cmu_df['subject'].unique()
    
    # 34 timing features expected
    # The real CMU dataset uses 'H.period', 'DD.period.t' etc. 
    # If synthetic, we generated F1..F34.
    feature_cols = [col for col in cmu_df.columns if col not in ['subject', 'sessionIndex', 'rep']]
    
    if len(feature_cols) < 34:
        # Padded fallback
        pass
        
    scores_dict = {}
    
    for user in users:
        user_data = cmu_df[cmu_df['subject'] == user]
        X = user_data[feature_cols].values
        
        # Fit OC-SVM
        clf = OneClassSVM(kernel='rbf', nu=0.1)
        clf.fit(X)
        
        # Save model
        model_path = os.path.join(models_dir, f"ocsvm_user_{user}.pkl")
        joblib.dump(clf, model_path)
        
        # Compute anomaly score for user based on their own normal sessions
        # Since it's normal data, they should have positive decision function usually.
        # Anomaly score: invert decision function so higher = more anomalous
        # Then normalize to 0-1
        decision_scores = clf.decision_function(X)
        
        # Shift and scale (heuristic approach for 0-1 range)
        # We invert so negative decision function becomes high anomaly
        inverted_scores = -decision_scores
        
        # Min-max scale
        min_s = inverted_scores.min()
        max_s = inverted_scores.max()
        if max_s > min_s:
            scaled = (inverted_scores - min_s) / (max_s - min_s)
        else:
            scaled = np.zeros_like(inverted_scores)
            
        scores_dict[user] = scaled.mean() # Average per user
        
    # Save the scores dict for easy retrieval later
    joblib.dump(scores_dict, os.path.join(models_dir, "keystroke_scores.pkl"))
    return scores_dict

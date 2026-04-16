import os
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, roc_curve, precision_recall_curve
import plotly.express as px
import plotly.graph_objects as go

def evaluate_ensemble(*args):
    return get_metrics()

def get_metrics(fused_df=None, models_dir="models", tau=None):
    if fused_df is None:
        try:
            fused_df = pd.read_csv(os.path.join("data", "fused_features_with_probs.csv"))
        except:
            return {}
            
    if tau is None:
        try:
            tau = joblib.load(os.path.join(models_dir, "threshold.pkl"))
        except:
            tau = 0.5
            
    if 'ensemble_prob' not in fused_df.columns:
        return {}
        
    y_true = fused_df['label']
    y_prob = fused_df['ensemble_prob']
    y_pred = (y_prob >= tau).astype(int)
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    if prec + rec > 0:
        f2 = (5 * prec * rec) / (4 * prec + rec)
    else:
        f2 = 0
        
    try:
        auc_roc = roc_auc_score(y_true, y_prob)
    except:
        auc_roc = 0
    try:
        auprc = average_precision_score(y_true, y_prob)
    except:
        auprc = 0
        
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2,2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0
        
    far = fp / (fp + tn) if (fp + tn) > 0 else 0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "f2_score": f2,
        "auc_roc": auc_roc,
        "auprc": auprc,
        "far": far,
        "frr": frr,
        "threats_detected": int(tp + fp),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn)
    }

def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    fig = px.imshow(cm, text_auto=True, color_continuous_scale='Reds',
                    labels=dict(x="Predicted Label", y="True Label", color="Count"),
                    x=['Normal', 'Insider'], y=['Normal', 'Insider'])
    fig.update_layout(title="Confusion Matrix", width=400, height=400)
    return fig

def plot_roc_curve(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_val = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0
    fig = px.line(x=fpr, y=tpr, labels={'x': 'False Positive Rate', 'y': 'True Positive Rate'})
    fig.add_shape(type='line', line=dict(dash='dash', color='gray'), x0=0, x1=1, y0=0, y1=1)
    fig.update_layout(title=f"ROC Curve (AUC = {auc_val:.4f})", width=500, height=400)
    return fig

def plot_pr_curve(y_true, y_prob):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    auprc_val = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0
    fig = px.line(x=recall, y=precision, labels={'x': 'Recall', 'y': 'Precision'})
    fig.update_layout(title=f"Precision-Recall Curve (AUPRC = {auprc_val:.4f})", width=500, height=400)
    return fig

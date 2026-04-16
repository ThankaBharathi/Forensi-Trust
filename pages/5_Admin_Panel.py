import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os
import joblib

st.set_page_config(page_title="Admin Panel", page_icon="⚙️", layout="wide")

st.title("⚙️ Administrator & SecOps Panel")

prob_path = "data/fused_features_with_probs.csv"
if not os.path.exists(prob_path):
    st.warning("⚠️ Pipeline not yet run. Go to Dashboard and click 'Run Full Pipeline'.")
    st.stop()

fused_df = pd.read_csv(prob_path)
best_tau = joblib.load("models/threshold.pkl")

# Generate Verdicts
fused_df['Verdict'] = np.where(fused_df['ensemble_prob'] >= best_tau, 'INSIDER THREAT', 'NORMAL')

# Filter
filter_option = st.radio("Filter Users by Verdict:", ["All", "Insider only", "Normal only"], horizontal=True)

display_df = fused_df[['user_id', 's_k', 's_l', 'ensemble_prob', 'Verdict']].copy()
display_df = display_df.rename(columns={
    'user_id': 'UserID',
    's_k': 'KeystrokeScore',
    's_l': 'LogScore',
    'ensemble_prob': 'ThreatProb'
})

if filter_option == "Insider only":
    display_df = display_df[display_df['Verdict'] == 'INSIDER THREAT']
elif filter_option == "Normal only":
    display_df = display_df[display_df['Verdict'] == 'NORMAL']

st.subheader("Global User Database")

search_term = st.text_input("Search by User ID:")
if search_term:
    display_df = display_df[display_df['UserID'].str.contains(search_term, case=False, na=False)]

st.dataframe(display_df, use_container_width=True)

csv = display_df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="Download Current View as CSV",
    data=csv,
    file_name='users_export.csv',
    mime='text/csv',
)

st.divider()

st.subheader("System Performance Validation")
st.markdown("Simulation of accuracy across threshold sweeps to validate threshold optimization.")
# Plot model accuracy over threshold sweep
y_true = fused_df['label']
y_prob = fused_df['ensemble_prob']

taus = np.arange(0.1, 0.91, 0.05)
accuracies = []
for t in taus:
    preds = (y_prob >= t).astype(int)
    acc = (preds == y_true).mean()
    accuracies.append(acc)

sweep_df = pd.DataFrame({'Threshold': taus, 'Accuracy': accuracies})
fig_sweep = px.line(sweep_df, x='Threshold', y='Accuracy', title="Model Accuracy vs Decision Threshold")
fig_sweep.add_vline(x=best_tau, line_dash="dash", line_color="red", annotation_text="Chosen Tau")
st.plotly_chart(fig_sweep, use_container_width=True)

st.divider()

st.warning("Advanced Actions")
if st.button("Purge Models & Restart Pipeline"):
    # Simply redirect back to Dashboard instructions or show a warning
    st.info("To re-run the pipeline with fresh parameters, go to the main Dashboard page and click 'Run Full Pipeline'.")

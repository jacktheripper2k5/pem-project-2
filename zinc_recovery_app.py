"""
=============================================================================
  ZINC RECOVERY PREDICTOR — Slag Fuming Process Optimization
  Built with Streamlit, Scikit-Learn, and Pandas
  
  Author  : Undergraduate Metallurgy Project
  Topic   : Optimizing Zinc Recovery from Lead Blast Furnace Slag via Slag Fuming
  Model   : Random Forest Regressor
=============================================================================

HOW TO RUN:
    1. Install dependencies:  pip install streamlit pandas scikit-learn matplotlib seaborn
    2. Place this file and 'zinc_recovery_slag_fuming.csv' in the same folder.
    3. In your terminal, run:  streamlit run zinc_recovery_app.py
=============================================================================
"""

# ── Standard library & third-party imports ───────────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# ═════════════════════════════════════════════════════════════════════════════
#  PAGE CONFIG  — Must be the very first Streamlit call
# ═════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Zinc Recovery Predictor",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═════════════════════════════════════════════════════════════════════════════
#  CUSTOM CSS  — Industrial / dark-forge aesthetic
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
  /* ── Google Fonts ── */
  @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Barlow+Condensed:wght@300;400;600;700&family=Barlow:wght@300;400&display=swap');

  /* ── Root palette ── */
  :root {
    --bg:       #0d0f14;
    --panel:    #151820;
    --border:   #2a2f3d;
    --accent:   #f5a623;   /* molten-orange */
    --accent2:  #4fc3f7;   /* electric-blue  */
    --text:     #cdd6f0;
    --muted:    #6b7490;
    --danger:   #ef5350;
    --ok:       #66bb6a;
  }

  /* ── Global ── */
  html, body, [class*="css"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Barlow', sans-serif;
    font-weight: 300;
  }

  /* ── Sidebar ── */
  section[data-testid="stSidebar"] {
    background: var(--panel) !important;
    border-right: 1px solid var(--border);
  }
  section[data-testid="stSidebar"] * { color: var(--text) !important; }

  /* ── Headers ── */
  h1, h2, h3, h4 {
    font-family: 'Barlow Condensed', sans-serif !important;
    letter-spacing: 0.05em;
    color: var(--accent) !important;
  }
  h1 { font-size: 2.6rem !important; font-weight: 700 !important; }
  h2 { font-size: 1.8rem !important; font-weight: 600 !important; }
  h3 { font-size: 1.3rem !important; font-weight: 600 !important; color: var(--accent2) !important; }

  /* ── Metric cards ── */
  [data-testid="metric-container"] {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px 20px;
  }
  [data-testid="metric-container"] label {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.72rem !important;
    color: var(--muted) !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
  }
  [data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'Barlow Condensed', sans-serif !important;
    font-size: 2rem !important;
    color: var(--accent) !important;
    font-weight: 700 !important;
  }

  /* ── Info / warning boxes ── */
  .info-box {
    background: #1a1f2e;
    border-left: 3px solid var(--accent2);
    border-radius: 4px;
    padding: 14px 18px;
    margin: 12px 0;
    font-size: 0.88rem;
    line-height: 1.6;
  }
  .warn-box {
    background: #1f1a10;
    border-left: 3px solid var(--accent);
    border-radius: 4px;
    padding: 14px 18px;
    margin: 12px 0;
    font-size: 0.88rem;
    line-height: 1.6;
  }
  .danger-box {
    background: #1f1212;
    border-left: 3px solid var(--danger);
    border-radius: 4px;
    padding: 14px 18px;
    margin: 12px 0;
    font-size: 0.88rem;
    line-height: 1.6;
  }

  /* ── Divider ── */
  hr { border-color: var(--border) !important; margin: 20px 0 !important; }

  /* ── Sliders ── */
  .stSlider > div > div > div > div { background: var(--accent) !important; }

  /* ── Monospace labels ── */
  .mono { font-family: 'Share Tech Mono', monospace; font-size: 0.8rem; color: var(--muted); }

  /* ── Prediction badge ── */
  .pred-badge {
    font-family: 'Barlow Condensed', sans-serif;
    font-size: 4rem;
    font-weight: 700;
    color: var(--accent);
    text-align: center;
    letter-spacing: 0.04em;
    line-height: 1;
  }
  .pred-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: var(--muted);
    text-align: center;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-top: 4px;
  }

  /* ── Streamlit plot backgrounds ── */
  .stPlotlyChart, .element-container { background: transparent !important; }

  /* ── Table ── */
  .dataframe { font-size: 0.82rem !important; }
  .dataframe thead th {
    background: #1a1f2e !important;
    color: var(--accent2) !important;
    font-family: 'Share Tech Mono', monospace;
    text-transform: uppercase;
    font-size: 0.72rem !important;
  }
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  MATPLOTLIB DARK THEME  — applied globally so every chart matches the UI
# ═════════════════════════════════════════════════════════════════════════════
plt.rcParams.update({
    "figure.facecolor":  "#0d0f14",
    "axes.facecolor":    "#151820",
    "axes.edgecolor":    "#2a2f3d",
    "axes.labelcolor":   "#cdd6f0",
    "xtick.color":       "#6b7490",
    "ytick.color":       "#6b7490",
    "text.color":        "#cdd6f0",
    "grid.color":        "#2a2f3d",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "monospace",
    "figure.dpi":        130,
})


# ═════════════════════════════════════════════════════════════════════════════
#  DATA LOADING  — cached so it only runs once per session
# ═════════════════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    """
    Load the CSV dataset generated from the synthetic slag fuming simulation.
    @st.cache_data ensures Streamlit doesn't reload the file on every slider move.
    """
    df = pd.read_csv("zinc_recovery_slag_fuming.csv")
    return df


# ═════════════════════════════════════════════════════════════════════════════
#  MODEL TRAINING  — cached so the Random Forest is trained only once
# ═════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def train_model(df: pd.DataFrame):
    """
    Train a Random Forest Regressor on the slag fuming dataset.

    Random Forests work by building many decision trees on random subsets of
    data, then averaging their predictions. This reduces overfitting and gives
    us a robust feature-importance ranking — perfect for metallurgical data
    that has nonlinear interactions (e.g., the FeO–temperature magnetite effect).

    Returns:
        model       : trained RandomForestRegressor
        X_test      : held-out feature matrix
        y_test      : held-out true labels
        feature_cols: list of input column names
        cv_r2       : 5-fold cross-validated R² score
    """
    # Define input features and the target variable
    feature_cols = [
        "Slag_Temperature_C",
        "Coal_to_Air_Ratio",
        "Slag_Basicity_CaO_SiO2",
        "Initial_Zn_in_Slag_pct",
        "FeO_Content_pct",
    ]
    target_col = "Zn_Recovery_Efficiency_pct"

    X = df[feature_cols].values
    y = df[target_col].values

    # 80/20 train-test split; random_state=42 for reproducibility
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Random Forest with 300 trees — more trees = more stable predictions
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,           # use all CPU cores
    )
    model.fit(X_train, y_train)

    # 5-fold cross-validation gives a more honest R² than a single train/test split
    cv_r2 = cross_val_score(model, X, y, cv=5, scoring="r2").mean()

    return model, X_test, y_test, feature_cols, cv_r2


# ═════════════════════════════════════════════════════════════════════════════
#  LOAD DATA & TRAIN
# ═════════════════════════════════════════════════════════════════════════════
df = load_data()
model, X_test, y_test, feature_cols, cv_r2 = train_model(df)

y_pred_test = model.predict(X_test)
r2           = r2_score(y_test, y_pred_test)
mae          = mean_absolute_error(y_test, y_pred_test)


# ═════════════════════════════════════════════════════════════════════════════
#  SIDEBAR — Operator Control Panel
# ═════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 8px 0 20px 0;'>
      <div style='font-family:"Barlow Condensed",sans-serif; font-size:1.4rem;
                  font-weight:700; color:#f5a623; letter-spacing:0.08em;'>
        ⚙️ OPERATOR CONTROLS
      </div>
      <div style='font-family:"Share Tech Mono",monospace; font-size:0.65rem;
                  color:#6b7490; letter-spacing:0.12em; margin-top:4px;'>
        ADJUST PROCESS PARAMETERS
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🌡️ Thermal Conditions")

    # ── Temperature slider ────────────────────────────────────────────────────
    # Higher temperature reduces slag viscosity and increases Zn vapor pressure,
    # which is the primary driving force for zinc fuming.
    temp = st.slider(
        "Slag Temperature (°C)",
        min_value=1150, max_value=1300, value=1230, step=5,
        help="Operating range: 1150–1300 °C. Higher T lowers viscosity and increases Zn partial pressure."
    )

    st.markdown("### 🔥 Combustion Parameters")

    # ── Coal-to-Air Ratio slider ──────────────────────────────────────────────
    # The reducing atmosphere (CO) is essential: ZnO + CO → Zn(g) + CO₂.
    # Too little coal = insufficient CO; too much = unburnt carbon cools the bath.
    coal_air = st.slider(
        "Coal-to-Air Ratio",
        min_value=0.08, max_value=0.20, value=0.14, step=0.005,
        format="%.3f",
        help="Optimal ~0.13–0.15. Controls CO partial pressure in the tuyere zone."
    )

    st.markdown("### ⚗️ Slag Chemistry")

    # ── Basicity slider ───────────────────────────────────────────────────────
    # Basicity = CaO/SiO₂. Low basicity → silicate network polymerization →
    # high viscosity → ZnO trapped inside slag → poor recovery.
    basicity = st.slider(
        "Slag Basicity (CaO/SiO₂)",
        min_value=0.80, max_value=1.60, value=1.20, step=0.05,
        format="%.2f",
        help="Basicity < 1.0 causes silicate polymerisation, drastically raising viscosity."
    )

    # ── Fixed parameters shown as info ───────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📋 Dataset Fixed Ranges")
    st.markdown("""
    <div class='mono'>
    Initial Zn in Slag : 4 – 14 wt%<br>
    FeO Content        : 15 – 35 wt%<br>
    <span style='color:#f5a623'>(Model uses dataset means for these)</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    # ── Model performance summary in sidebar ─────────────────────────────────
    st.markdown("""
    <div style='font-family:"Barlow Condensed",sans-serif; font-size:1.1rem;
                font-weight:600; color:#4fc3f7; letter-spacing:0.06em;
                margin-bottom:8px;'>
      MODEL HEALTH
    </div>
    """, unsafe_allow_html=True)
    st.metric("R² (test set)",       f"{r2:.3f}")
    st.metric("MAE (test set)",      f"{mae:.2f} %")
    st.metric("CV R² (5-fold)",      f"{cv_r2:.3f}")
    st.markdown("""
    <div class='mono' style='margin-top:8px;'>
    n_estimators : 300<br>
    max_depth    : 10<br>
    train/test   : 80 / 20
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN CONTENT
# ═════════════════════════════════════════════════════════════════════════════

# ── Page title ────────────────────────────────────────────────────────────────
st.markdown("""
<div style='border-bottom: 1px solid #2a2f3d; padding-bottom: 16px; margin-bottom: 24px;'>
  <div style='font-family:"Share Tech Mono",monospace; font-size:0.7rem;
              color:#6b7490; letter-spacing:0.18em; text-transform:uppercase;
              margin-bottom:4px;'>
    METALLURGICAL PROCESS INTELLIGENCE  //  LEAD BLAST FURNACE SLAG
  </div>
  <h1>Zinc Recovery Predictor</h1>
  <div style='font-family:"Barlow",sans-serif; font-size:1rem; color:#8a92b0;
              font-weight:300; max-width:720px; line-height:1.6;'>
    A Random Forest model trained on 500 synthetic data points from a
    <strong style='color:#cdd6f0;'>slag fuming simulation</strong>.
    Adjust the process parameters in the sidebar to see how the model
    predicts zinc recovery efficiency in real time.
  </div>
</div>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  LIVE PREDICTION
# ═════════════════════════════════════════════════════════════════════════════

# Use dataset mean for the two parameters not on sliders
mean_zn  = df["Initial_Zn_in_Slag_pct"].mean()
mean_feo = df["FeO_Content_pct"].mean()

# Build the single-row input vector and predict
input_vector = np.array([[temp, coal_air, basicity, mean_zn, mean_feo]])
predicted_recovery = model.predict(input_vector)[0]
predicted_recovery = float(np.clip(predicted_recovery, 0, 100))

# Colour the badge based on recovery tier
if predicted_recovery >= 60:
    badge_color = "#66bb6a"      # green  — good
    tier_label  = "EFFICIENT OPERATION"
elif predicted_recovery >= 35:
    badge_color = "#f5a623"      # orange — moderate
    tier_label  = "MODERATE RECOVERY"
else:
    badge_color = "#ef5350"      # red    — poor
    tier_label  = "LOW RECOVERY — CHECK PARAMETERS"

# ── Prediction section ────────────────────────────────────────────────────────
st.markdown("## 🎯 Live Prediction")

col_pred, col_gauge, col_interpret = st.columns([1, 1.5, 2.5])

with col_pred:
    st.markdown(f"""
    <div style='background:#151820; border:1px solid #2a2f3d; border-radius:10px;
                padding:28px 20px; text-align:center;'>
      <div style='font-family:"Share Tech Mono",monospace; font-size:0.65rem;
                  color:#6b7490; letter-spacing:0.14em; text-transform:uppercase;
                  margin-bottom:8px;'>PREDICTED ZINC RECOVERY</div>
      <div style='font-family:"Barlow Condensed",sans-serif; font-size:4.2rem;
                  font-weight:700; color:{badge_color}; line-height:1;'>
        {predicted_recovery:.1f}<span style='font-size:1.8rem; font-weight:400;'>%</span>
      </div>
      <div style='font-family:"Share Tech Mono",monospace; font-size:0.62rem;
                  color:{badge_color}; letter-spacing:0.1em; margin-top:8px;'>
        {tier_label}
      </div>
    </div>
    """, unsafe_allow_html=True)

with col_gauge:
    # ── Horizontal bar gauge ──────────────────────────────────────────────────
    fig_g, ax_g = plt.subplots(figsize=(3.6, 1.9))
    # Background track
    ax_g.barh(0, 100, height=0.45, color="#2a2f3d", zorder=1)
    # Filled portion
    ax_g.barh(0, predicted_recovery, height=0.45,
              color=badge_color, zorder=2, alpha=0.9)
    # Tick lines at 0, 25, 50, 75, 100
    for v in [25, 50, 75]:
        ax_g.axvline(v, color="#0d0f14", lw=1.4, zorder=3)
    ax_g.set_xlim(0, 100)
    ax_g.set_ylim(-0.5, 0.5)
    ax_g.set_yticks([])
    ax_g.set_xticks([0, 25, 50, 75, 100])
    ax_g.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7)
    ax_g.set_title("Recovery Gauge", fontsize=8, color="#6b7490", pad=8)
    ax_g.text(predicted_recovery + 1, 0, f"{predicted_recovery:.1f}%",
              va="center", ha="left", color=badge_color, fontsize=9, fontweight="bold")
    fig_g.tight_layout(pad=0.5)
    st.pyplot(fig_g)
    plt.close(fig_g)

with col_interpret:
    # ── Dynamic metallurgical interpretation ─────────────────────────────────
    st.markdown("#### Metallurgical Interpretation")

    notes = []

    # Temperature note
    if temp < 1200:
        notes.append(("warn", "⚠️ <b>Low temperature</b> — slag viscosity is high, "
                      "restricting mass transfer of Zn²⁺ to the gas–slag interface. "
                      "Consider raising temperature above 1200 °C."))
    elif temp > 1270:
        notes.append(("info", "✅ <b>High temperature</b> — favourable Zn partial pressure "
                      "and low viscosity. Watch for excessive Fe fuming and refractory wear."))
    else:
        notes.append(("info", "✅ <b>Temperature nominal</b> — good balance of viscosity "
                      "and vapour pressure."))

    # Coal-to-air ratio note
    if coal_air < 0.10:
        notes.append(("danger", "🔴 <b>CO-deficient atmosphere</b> — ZnO → Zn(g) + CO₂ "
                      "reaction is starved of reductant. Increase coal injection rate."))
    elif coal_air > 0.17:
        notes.append(("warn", "⚠️ <b>Excess coal</b> — unburnt carbon absorbs heat, "
                      "lowering bath temperature and impeding fuming kinetics."))
    else:
        notes.append(("info", "✅ <b>Coal-to-air ratio optimal</b> — reducing atmosphere "
                      "is well-established in the tuyere zone."))

    # Basicity note
    if basicity < 0.95:
        notes.append(("danger", "🔴 <b>Critically low basicity</b> — SiO₂ chains polymerise "
                      "the melt. Viscosity spikes sharply, trapping ZnO and drastically "
                      "reducing recovery. Add lime (CaO) immediately."))
    elif basicity < 1.1:
        notes.append(("warn", "⚠️ <b>Sub-optimal basicity</b> — approaching the silicate "
                      "polymerisation threshold. Recovery sensitivity is high here."))
    else:
        notes.append(("info", "✅ <b>Basicity healthy</b> — slag fluidity is adequate "
                      "for Zn mass transport."))

    box_map = {"info": "info-box", "warn": "warn-box", "danger": "danger-box"}
    for kind, text in notes:
        st.markdown(f"<div class='{box_map[kind]}'>{text}</div>",
                    unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — Feature Importance & Partial Dependency
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("## 📊 What Drives Zinc Recovery?")
st.markdown("""
<div class='info-box'>
  <b>Feature Importance</b> (left) shows the average reduction in prediction error
  each variable contributes across all 300 decision trees — a higher value means the
  model splits on that feature more often. <b>Partial Dependency</b> (right) isolates
  the effect of one variable while holding all others constant at their mean.
</div>
""", unsafe_allow_html=True)

col_fi, col_pd = st.columns([1.2, 1.8])

with col_fi:
    # ── Feature importance horizontal bar chart ───────────────────────────────
    importances = model.feature_importances_
    labels      = [
        "Temperature (°C)",
        "Coal/Air Ratio",
        "Basicity (CaO/SiO₂)",
        "Initial Zn (%)",
        "FeO Content (%)",
    ]
    order       = np.argsort(importances)           # sort ascending for horiz bar
    sorted_imp  = importances[order]
    sorted_lbl  = [labels[i] for i in order]

    accent_colors = ["#4fc3f7" if i == order[-1] else "#f5a623"
                     if i == order[-2] else "#8a92b0" for i in order]

    fig_fi, ax_fi = plt.subplots(figsize=(5.5, 3.4))
    bars = ax_fi.barh(sorted_lbl, sorted_imp * 100,
                      color=accent_colors, height=0.55, alpha=0.88)

    # Value labels inside bars
    for bar, val in zip(bars, sorted_imp * 100):
        ax_fi.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                   f"{val:.1f}%", va="center", ha="left",
                   fontsize=8, color="#cdd6f0")

    ax_fi.set_xlabel("Importance Score (%)", fontsize=8, labelpad=6)
    ax_fi.set_title("Random Forest Feature Importance", fontsize=9,
                    color="#cdd6f0", pad=10)
    ax_fi.set_xlim(0, max(sorted_imp) * 120)
    ax_fi.grid(axis="x")
    ax_fi.tick_params(labelsize=8)
    fig_fi.tight_layout(pad=1)
    st.pyplot(fig_fi)
    plt.close(fig_fi)

with col_pd:
    # ── Partial dependency for the three slider variables ─────────────────────
    pd_feature = st.selectbox(
        "Select variable for Partial Dependency Plot:",
        options=feature_cols,
        format_func=lambda x: x.replace("_", " ").replace("pct", "%"),
        index=0,                   # default: temperature
    )

    feat_idx = feature_cols.index(pd_feature)
    feat_range = np.linspace(
        df[pd_feature].min(), df[pd_feature].max(), 80
    )

    # Build grid: vary chosen feature, hold others at mean
    base_row = df[feature_cols].mean().values.copy()
    grid     = np.tile(base_row, (80, 1))
    grid[:, feat_idx] = feat_range

    pd_preds = model.predict(grid)

    fig_pd, ax_pd = plt.subplots(figsize=(6, 3.4))
    ax_pd.plot(feat_range, pd_preds, color="#f5a623", lw=2.2, zorder=3)
    ax_pd.fill_between(feat_range, pd_preds, alpha=0.12, color="#f5a623", zorder=2)

    # Mark the current slider value if it's one of the three we expose
    slider_vals = {
        "Slag_Temperature_C":      temp,
        "Coal_to_Air_Ratio":       coal_air,
        "Slag_Basicity_CaO_SiO2":  basicity,
    }
    if pd_feature in slider_vals:
        cur_val = slider_vals[pd_feature]
        cur_pred = model.predict(
            base_row.reshape(1, -1).__class__(
                [[base_row[i] if i != feat_idx else cur_val
                  for i in range(len(feature_cols))]]
            )
        )[0]
        ax_pd.axvline(cur_val, color="#4fc3f7", lw=1.5, ls="--", alpha=0.8)
        ax_pd.scatter([cur_val], [cur_pred], color="#4fc3f7", s=70, zorder=5)
        ax_pd.annotate(f"  current\n  {cur_val:.3g}",
                       (cur_val, cur_pred), fontsize=7,
                       color="#4fc3f7", va="bottom")

    ax_pd.set_xlabel(pd_feature.replace("_", " "), fontsize=8)
    ax_pd.set_ylabel("Predicted Zn Recovery (%)", fontsize=8)
    ax_pd.set_title(f"Partial Dependency — {pd_feature.replace('_',' ')}",
                    fontsize=9, color="#cdd6f0", pad=10)
    ax_pd.grid()
    ax_pd.tick_params(labelsize=8)
    fig_pd.tight_layout(pad=1)
    st.pyplot(fig_pd)
    plt.close(fig_pd)


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — Model Diagnostics
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("## 🔬 Model Diagnostics")

col_diag1, col_diag2 = st.columns(2)

with col_diag1:
    # ── Predicted vs Actual scatter ───────────────────────────────────────────
    fig_pv, ax_pv = plt.subplots(figsize=(5.2, 4))
    sc = ax_pv.scatter(y_test, y_pred_test, alpha=0.55, s=22,
                       c=y_pred_test, cmap="YlOrRd", zorder=3)
    # Perfect-fit diagonal
    lo, hi = min(y_test.min(), y_pred_test.min()), max(y_test.max(), y_pred_test.max())
    ax_pv.plot([lo, hi], [lo, hi], "--", color="#4fc3f7", lw=1.5, label="Perfect fit")
    ax_pv.set_xlabel("Actual Zn Recovery (%)", fontsize=8)
    ax_pv.set_ylabel("Predicted Zn Recovery (%)", fontsize=8)
    ax_pv.set_title("Predicted vs. Actual (Test Set)", fontsize=9,
                    color="#cdd6f0", pad=10)
    ax_pv.legend(fontsize=7)
    ax_pv.grid()
    ax_pv.tick_params(labelsize=8)
    plt.colorbar(sc, ax=ax_pv, pad=0.02, label="Predicted value").ax.tick_params(labelsize=7)
    fig_pv.tight_layout(pad=1)
    st.pyplot(fig_pv)
    plt.close(fig_pv)

with col_diag2:
    # ── Residuals histogram ───────────────────────────────────────────────────
    residuals = y_test - y_pred_test
    fig_r, ax_r = plt.subplots(figsize=(5.2, 4))
    ax_r.hist(residuals, bins=28, color="#f5a623", edgecolor="#0d0f14",
              alpha=0.82, linewidth=0.4)
    ax_r.axvline(0, color="#4fc3f7", lw=1.8, ls="--", label="Zero error")
    ax_r.axvline(residuals.mean(), color="#ef5350", lw=1.5, ls=":",
                 label=f"Mean residual: {residuals.mean():.2f}%")
    ax_r.set_xlabel("Residual (Actual − Predicted) %", fontsize=8)
    ax_r.set_ylabel("Count", fontsize=8)
    ax_r.set_title("Residual Distribution", fontsize=9, color="#cdd6f0", pad=10)
    ax_r.legend(fontsize=7)
    ax_r.grid(axis="y")
    ax_r.tick_params(labelsize=8)
    fig_r.tight_layout(pad=1)
    st.pyplot(fig_r)
    plt.close(fig_r)


# ── Metric row ────────────────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
m1.metric("R² Score",        f"{r2:.4f}",      help="Fraction of variance explained by the model (1.0 = perfect)")
m2.metric("MAE",             f"{mae:.2f} %",   help="Mean Absolute Error on the held-out test set")
m3.metric("CV R² (5-fold)",  f"{cv_r2:.4f}",   help="Cross-validated R² — more honest than single-split R²")
m4.metric("Training rows",   f"{int(len(df)*0.8)}",  help="80% of 500 rows used for training")


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — Dataset Explorer
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("## 🗄️ Dataset Explorer")

with st.expander("Show raw data & statistics", expanded=False):
    tab1, tab2 = st.tabs(["📋 Sample Rows", "📈 Descriptive Statistics"])
    with tab1:
        st.dataframe(df.head(50), use_container_width=True)
    with tab2:
        st.dataframe(df.describe().round(3), use_container_width=True)

# ── Correlation heatmap ───────────────────────────────────────────────────────
with st.expander("Show correlation heatmap", expanded=False):
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig_hm, ax_hm = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", ax=ax_hm,
                cmap="YlOrRd", linewidths=0.5, linecolor="#0d0f14",
                annot_kws={"size": 8}, cbar_kws={"shrink": 0.8})
    ax_hm.set_title("Pearson Correlation Matrix", fontsize=10,
                    color="#cdd6f0", pad=10)
    ax_hm.tick_params(labelsize=7.5)
    fig_hm.tight_layout(pad=1)
    st.pyplot(fig_hm)
    plt.close(fig_hm)


# ═════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — Metallurgical Background
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown("## 📚 Process Background")

col_bg1, col_bg2 = st.columns(2)

with col_bg1:
    st.markdown("""
    <div class='info-box'>
    <b style='color:#4fc3f7;'>What is Slag Fuming?</b><br><br>
    Slag fuming is a pyrometallurgical process used to recover zinc from
    lead blast furnace slag, which typically contains 4–14 wt% ZnO.
    Pulverised coal and air are injected through submerged tuyeres, creating
    a powerful reducing atmosphere in the molten slag bath.<br><br>
    The primary reaction is:<br>
    <code style='color:#f5a623;'>ZnO(slag) + CO(g) → Zn(g) + CO₂(g)</code><br><br>
    Zinc vapour rises through the bath, oxidises in the freeboard to ZnO,
    and is collected as crude zinc oxide fume, which is then further refined.
    </div>
    """, unsafe_allow_html=True)

with col_bg2:
    st.markdown("""
    <div class='warn-box'>
    <b style='color:#f5a623;'>Key Metallurgical Trade-offs</b><br><br>
    <b>Basicity &lt; 1.0:</b> SiO₂ forms long silicate chains (polymerisation),
    raising slag viscosity by orders of magnitude. ZnO becomes trapped
    and recovery plummets — the model encodes this as a sharp non-linear penalty.<br><br>
    <b>High FeO at low T:</b> At temperatures below ~1250 °C and FeO &gt; 25 wt%,
    magnetite (Fe₃O₄) begins to crystallise. Solid magnetite particles physically
    occlude ZnO droplets, preventing their reduction and removal.<br><br>
    <b>Coal/Air imbalance:</b> Too lean = insufficient CO for reduction. Too rich
    = unburnt carbon acts as a heat sink, cooling the bath and inhibiting fuming.
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  FOOTER
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style='margin-top:40px; border-top:1px solid #2a2f3d; padding-top:16px;
            font-family:"Share Tech Mono",monospace; font-size:0.65rem;
            color:#4a5070; text-align:center; letter-spacing:0.08em;'>
  ZINC RECOVERY PREDICTOR  //  RANDOM FOREST v1.0  //  METALLURGY DEPT  //
  MODEL: sklearn RandomForestRegressor  //  DATA: 500-ROW SYNTHETIC SLAG FUMING DATASET
</div>
""", unsafe_allow_html=True)

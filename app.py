"""
Streamlit App — Interactive Bias Detection & Debiasing Demo
Paste a job description → Get bias analysis, score, and debiased rewrite.
"""
import os
import sys
import streamlit as st

# Ensure imports work
sys.path.insert(0, os.path.dirname(__file__))

from bias_detector import BiasDetector, suggest_debiased_rewrite
from counterfactual_augmentation import counterfactual_gender_swap
from generate_dataset import generate_dataset
from counterfactual_augmentation import augment_dataset_with_cda

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="AI Bias Detector — Job Description Analyzer",
    page_icon="🔍",
    layout="wide",
)

# ============================================================================
# CUSTOM CSS
# ============================================================================
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    .main-header h1 { color: white; margin: 0; font-size: 2.2rem; }
    .main-header p { color: rgba(255,255,255,0.9); margin: 0.5rem 0 0 0; }
    .bias-score-high {
        background: linear-gradient(135deg, #ff6b6b, #ee5a24);
        color: white; padding: 1.5rem; border-radius: 12px;
        text-align: center; font-size: 1.5rem; font-weight: bold;
    }
    .bias-score-low {
        background: linear-gradient(135deg, #2ecc71, #27ae60);
        color: white; padding: 1.5rem; border-radius: 12px;
        text-align: center; font-size: 1.5rem; font-weight: bold;
    }
    .bias-score-medium {
        background: linear-gradient(135deg, #f39c12, #e67e22);
        color: white; padding: 1.5rem; border-radius: 12px;
        text-align: center; font-size: 1.5rem; font-weight: bold;
    }
    .change-item {
        background: #f0f8ff;
        padding: 0.5rem 1rem;
        border-radius: 8px;
        margin: 0.3rem 0;
        border-left: 4px solid #667eea;
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# HEADER
# ============================================================================
st.markdown("""
<div class="main-header">
    <h1>🔍 AI Bias Detector for Job Descriptions</h1>
    <p>Detect gendered, age, and racial bias in hiring language — powered by Fairness-Aware ML</p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# TRAIN MODEL (cached)
# ============================================================================
@st.cache_resource
def load_or_train_model():
    """Train or load the bias detection model."""
    model_path = os.path.join(os.path.dirname(__file__), "models", "baseline_model.pkl")
    
    model = BiasDetector(max_features=3000)
    
    if os.path.exists(model_path):
        model.load(model_path)
    else:
        # Train on-the-fly
        dataset = generate_dataset(n_samples=2000, bias_ratio=0.5)
        augmented = augment_dataset_with_cda(dataset, ["gender", "name_gender"])
        texts = [d["text"] for d in augmented]
        labels = [d["label"] for d in augmented]
        model.train(texts, labels, mode="cda")
        model.save(model_path)
    
    return model

model = load_or_train_model()

# ============================================================================
# MAIN UI
# ============================================================================
col_input, col_output = st.columns([1, 1])

with col_input:
    st.subheader("📝 Paste Your Job Description")
    
    sample_biased = """We are looking for an aggressive rockstar Software Engineer who can crush the competition. He should be a dominant leader who thrives in a competitive environment. He himself should have 5+ years of experience in Python. We need a young digital native with hacker mentality. Native English speaker required."""
    
    sample_neutral = """We are hiring a skilled Software Engineer who can collaborate with our inclusive team. The ideal candidate thrives in a supportive environment and has 5+ years of experience in Python. We welcome candidates of all backgrounds and experience levels."""
    
    preset = st.selectbox("Load a sample:", ["Custom", "Example: Biased JD", "Example: Neutral JD"])
    
    if preset == "Example: Biased JD":
        default_text = sample_biased
    elif preset == "Example: Neutral JD":
        default_text = sample_neutral
    else:
        default_text = ""
    
    user_text = st.text_area(
        "Job description text:",
        value=default_text,
        height=250,
        placeholder="Paste a job description here to analyze for bias..."
    )
    
    analyze_btn = st.button("🔍 Analyze for Bias", type="primary", use_container_width=True)

with col_output:
    if analyze_btn and user_text.strip():
        # Run prediction
        result = model.predict(user_text)
        score = model.get_bias_score(user_text)
        
        # Score display
        st.subheader("📊 Bias Analysis Results")
        
        if score >= 70:
            css_class = "bias-score-high"
            emoji = "🔴"
            verdict = "HIGH BIAS DETECTED"
        elif score >= 40:
            css_class = "bias-score-medium"
            emoji = "🟡"
            verdict = "MODERATE BIAS"
        else:
            css_class = "bias-score-low"
            emoji = "🟢"
            verdict = "LOW BIAS"
        
        st.markdown(f'<div class="{css_class}">{emoji} {verdict} — Score: {score}%</div>', unsafe_allow_html=True)
        
        # Metrics
        st.markdown("")
        m1, m2, m3 = st.columns(3)
        m1.metric("Bias Probability", f"{result['bias_probability']:.1%}")
        m2.metric("Confidence", f"{result['confidence']:.1%}")
        m3.metric("Model Mode", result['model_mode'].upper())
        
        # Bias indicators
        if result.get("bias_indicators"):
            st.subheader("🚩 Top Bias Indicators")
            for ind in result["bias_indicators"][:5]:
                importance = ind["importance"]
                bar = "█" * max(1, int(abs(importance) * 20))
                color = "red" if importance > 0 else "green"
                st.markdown(f"- **{ind['term']}** — importance: `{importance:.3f}` {bar}")
        
        # Debiased rewrite
        st.subheader("✏️ Debiased Rewrite Suggestion")
        rewrite = suggest_debiased_rewrite(user_text)
        
        if rewrite["n_changes"] > 0:
            st.success(f"Made {rewrite['n_changes']} debiasing changes:")
            for change in rewrite["changes"]:
                st.markdown(f'<div class="change-item">{change}</div>', unsafe_allow_html=True)
            
            st.text_area("Debiased version:", value=rewrite["rewritten"], height=200, disabled=True)
        else:
            st.info("No direct term replacements needed. The text may have structural bias that requires manual review.")
        
        if rewrite["remaining_flags"]:
            st.warning(f"⚠️ Remaining flagged terms: {', '.join(rewrite['remaining_flags'][:5])}")
        
        # Counterfactual flip test
        st.subheader("🔄 Counterfactual Flip Test")
        cf_text = counterfactual_gender_swap(user_text)
        cf_score = model.get_bias_score(cf_text)
        score_diff = abs(score - cf_score)
        
        st.markdown(f"**Original score:** {score}% → **Gender-flipped score:** {cf_score}%")
        if score_diff > 15:
            st.error(f"⚠️ Score changed by {score_diff:.1f}% after gender flip — indicates gender-dependent bias in the model's features!")
        else:
            st.success(f"✅ Score only changed by {score_diff:.1f}% — model is reasonably gender-invariant.")
        
        with st.expander("View gender-flipped text"):
            st.text_area("Flipped version:", value=cf_text, height=150, disabled=True)
    
    elif analyze_btn:
        st.warning("Please paste a job description to analyze.")

# ============================================================================
# SIDEBAR — INFO
# ============================================================================
with st.sidebar:
    st.header("ℹ️ About This Tool")
    st.markdown("""
    This tool uses **Fairness-Aware ML** to detect and mitigate 
    bias in job descriptions, solving a core challenge faced by 
    companies like **Textio**.
    
    ### Methods Used:
    1. **Bias Detection** — TF-IDF + Logistic Regression
    2. **Counterfactual Data Augmentation** — Gender/name swapping
    3. **Adversarial Debiasing** — Feature masking via adversarial network
    4. **Debiased Rewriting** — Rule-based term replacement
    
    ### Bias Categories:
    - 🔵 **Gender** — Masculine/feminine coded language
    - 🟠 **Age** — "Digital native", "fresh grad"
    - 🔴 **Racial** — "Native English speaker required"
    
    ### Research References:
    - Gaucher et al. (2011) — Gendered wording in job ads
    - Zmigrod et al. (2019) — Counterfactual data augmentation
    - Zhang et al. (2018) — Adversarial debiasing
    """)
    
    st.markdown("---")
    st.markdown("**Built by Kunal** | Targeting Textio")

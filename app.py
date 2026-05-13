import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="Fake Job Detection",
    page_icon="💼",
    layout="wide"
)

# =========================================
# LOAD MODEL
# =========================================

MODEL_PATH = "Chatura11/fake-job-bert-model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()

# =========================================
# PREDICTION FUNCTION
# =========================================

def predict_fake_job(text):

    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=256,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probs = F.softmax(outputs.logits, dim=1)

    prediction = torch.argmax(probs, dim=1).item()
    confidence = probs[0][prediction].item()

    return prediction, confidence

# =========================================
# CUSTOM CSS
# =========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #eef2ff 0%,
        #f8e8f3 100%
    );
}

/* Main Container */
.main-container {
    padding-top: 20px;
}

/* Header Box */
.header-box {
    background: linear-gradient(
        135deg,
        rgba(220,230,255,0.75),
        rgba(255,220,235,0.75)
    );

    backdrop-filter: blur(10px);

    padding: 35px;

    border-radius: 28px;

    text-align: center;

    border: 1px solid rgba(255,255,255,0.5);

    box-shadow: 0px 8px 25px rgba(0,0,0,0.06);

    margin-bottom: 40px;
}

.header-box h1 {

    color: #142c8e;

    font-size: 60px;

    font-weight: 800;
}

.header-box p {

    color: #4b5563;

    font-size: 22px;

    margin-top: 10px;
}

/* Section Heading */
.section-title {

    font-size: 30px;

    font-weight: 700;

    color: #142c8e;

    margin-bottom: 15px;
}

/* Text Area */
textarea {

    background: rgba(255,255,255,0.35) !important;

    border-radius: 22px !important;

    border: 2px solid rgba(180,160,255,0.35) !important;

    color: #111827 !important;

    font-size: 20px !important;

    padding: 18px !important;

    box-shadow: 0px 4px 18px rgba(0,0,0,0.04);
}

/* Analyze Button */
.stButton>button {

    background: linear-gradient(
        135deg,
        #5b7cff,
        #d946ef
    );

    color: white;

    border: none;

    border-radius: 18px;

    padding: 15px 40px;

    font-size: 24px;

    font-weight: 700;

    box-shadow: 0px 6px 20px rgba(91,124,255,0.35);

    transition: 0.3s;
}

.stButton>button:hover {

    transform: scale(1.03);

    background: linear-gradient(
        135deg,
        #4f6cff,
        #c026d3
    );
}

/* Result Box */
.result-real {

    background: rgba(220,252,231,0.8);

    padding: 25px;

    border-radius: 22px;

    text-align: center;

    font-size: 30px;

    font-weight: bold;

    color: #166534;

    margin-top: 25px;

    box-shadow: 0px 5px 18px rgba(0,0,0,0.05);
}

.result-fake {

    background: rgba(254,226,226,0.8);

    padding: 25px;

    border-radius: 22px;

    text-align: center;

    font-size: 30px;

    font-weight: bold;

    color: #991b1b;

    margin-top: 25px;

    box-shadow: 0px 5px 18px rgba(0,0,0,0.05);
}

/* Info Card */
.info-card {

    background: rgba(255,255,255,0.35);

    padding: 22px;

    border-radius: 22px;

    margin-top: 20px;

    box-shadow: 0px 4px 18px rgba(0,0,0,0.05);

    border: 1px solid rgba(255,255,255,0.4);
}

/* Tip Box */
.tip-box {

    background: rgba(255,255,255,0.30);

    padding: 18px;

    border-radius: 18px;

    margin-top: 30px;

    color: #1e3a8a;

    font-size: 18px;

    border: 1px solid rgba(255,255,255,0.4);
}

</style>
""", unsafe_allow_html=True)

# =========================================
# HEADER
# =========================================

st.markdown("""
<div class="header-box">
    <h1>💼 Fake Job Posting Detection</h1>
    <p>BERT-Based Intelligent Job Fraud Detection System</p>
</div>
""", unsafe_allow_html=True)

# =========================================
# INPUT SECTION
# =========================================

st.markdown(
    '<div class="section-title">📝 Enter Job Posting</div>',
    unsafe_allow_html=True
)

job_text = st.text_area(
    "",
    height=300,
    placeholder="""
Paste complete job posting here...

Example:
- No qualification needed
- No interview
- Earn ₹50,000 weekly
"""
)

# =========================================
# BUTTON
# =========================================

if st.button("🔍 Analyze Job Posting"):

    if job_text.strip() == "":
        st.warning("Please enter job details first.")

    else:

        prediction, confidence = predict_fake_job(job_text)

        confidence_percent = round(confidence * 100, 2)

        # IMPORTANT:
        # 0 = REAL
        # 1 = FAKE
        # If reversed, swap below

        if prediction == 1:

            st.markdown(f"""
            <div class="result-fake">
                ⚠️ Fake Job Posting Detected
                <br><br>
                Confidence: {confidence_percent}%
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="info-card">

            <h3>🚩 Warning Signs</h3>

                Requests for money/payment
                Unrealistic salary offers
                No official company details
                Suspicious Gmail/Yahoo email IDs
                Urgent pressure to join immediately
            

            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class="result-real">
                ✅ Genuine Job Posting
                <br><br>
                Confidence: {confidence_percent}%
            </div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="info-card">

            <h3>✅ Recommendation</h3>

            This job posting appears legitimate based on AI analysis.
            However, always verify company details before applying.

            </div>
            """, unsafe_allow_html=True)

# =========================================
# TIP BOX
# =========================================

st.markdown("""
<div class="tip-box">
ℹ️ Tip: Provide complete job description for better prediction accuracy.
</div>
""", unsafe_allow_html=True)
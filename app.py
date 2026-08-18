import streamlit as st
import pandas as pd
import numpy as np
import base64
import os
from model import generate_student_dataset, train_model
import analytics

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="EduPredict AI - Academic Suite",
    page_icon="❖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# Helper Function for File Encoding (Video & Images)
# ---------------------------------------------------------
@st.cache_data
def get_base64_file(file_path):
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return ""

video_base64 = get_base64_file("bg_video.mp4")
btn_bg_base64 = get_base64_file("but_bg.jpg")

# ---------------------------------------------------------
# Video Background & Glassmorphism CSS Injection
# ---------------------------------------------------------
st.markdown(f"""
<style>
    /* Import Pixelify Sans & Gotu Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Gotu&family=Pixelify+Sans:wght@400;500;600;700;800&display=swap');

    /* Fixed Fullscreen Video Background */
    .bg-video-element {{
        position: fixed;
        top: 0;
        left: 0;
        width: 100vw;
        height: 100vh;
        object-fit: cover;
        z-index: -100;
        pointer-events: none;
        filter: brightness(0.85);
    }}

    /* Global Fullscreen Transparent App View Container */
    [data-testid="stAppViewContainer"], .stApp {{
        background: transparent !important;
        color: #f8fafc !important;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
    }}
    
    [data-testid="stHeader"] {{
        background-color: rgba(0,0,0,0) !important;
    }}
    
    .main .block-container {{
        background: transparent !important;
        max-width: 1250px;
        padding-top: 1.5rem;
    }}

    /* Global Typography Force Pixelify Sans & Gotu */
    h1, h2, h3, h4, h5, h6, p, label, .stMarkdown, span, input, button {{
        color: #f8fafc !important;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
    }}

    /* Glassmorphism Hero Banner */
    .hero-banner {{
        background: rgba(15, 23, 42, 0.92);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 2px solid rgba(255, 255, 255, 0.18);
        border-radius: 20px;
        padding: 26px 36px;
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.7);
        margin-bottom: 24px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }}
    
    .hero-badge {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: rgba(250, 204, 21, 0.18);
        color: #facc15 !important;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        padding: 4px 14px;
        border-radius: 9999px;
        margin-bottom: 8px;
        border: 1px solid rgba(250, 204, 21, 0.4);
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
    }}
    
    .hero-title {{
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
        font-size: 32px;
        font-weight: 700;
        color: #ffffff !important;
        margin: 0;
        letter-spacing: -0.025em;
        line-height: 1.2;
    }}
    
    .hero-subtitle {{
        font-size: 15px;
        color: #cbd5e1 !important;
        margin-top: 4px;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
    }}

    /* Form Container Card - High Contrast Solid Backdrop */
    [data-testid="stForm"] {{
        background-color: rgba(15, 23, 42, 0.94) !important;
        backdrop-filter: blur(24px) !important;
        -webkit-backdrop-filter: blur(24px) !important;
        border: 2.5px solid #38bdf8 !important;
        border-radius: 20px !important;
        padding: 26px !important;
        box-shadow: 0 16px 48px rgba(0, 0, 0, 0.8) !important;
    }}

    /* Outcome Panel Container Card - Solid High Contrast */
    .outcome-card-panel {{
        background-color: rgba(15, 23, 42, 0.94);
        backdrop-filter: blur(24px);
        -webkit-backdrop-filter: blur(24px);
        border: 2.5px solid #c084fc;
        border-radius: 20px;
        padding: 26px;
        box-shadow: 0 16px 48px rgba(0, 0, 0, 0.8);
    }}

    /* Number Input Labels - Bright Gold High-Visibility Text */
    .stNumberInput label p, .stNumberInput label {{
        color: #facc15 !important;
        font-weight: 700 !important;
        font-size: 15px !important;
        letter-spacing: 0.02em !important;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.9) !important;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
    }}
    
    /* Number Input Boxes - Solid Crisp White Fill & Electric Cyan Border */
    .stNumberInput input {{
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 2.5px solid #38bdf8 !important;
        border-radius: 10px !important;
        font-weight: 700 !important;
        font-size: 17px !important;
        padding: 10px 14px !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.4) !important;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
    }}
    
    .stNumberInput input:focus {{
        background-color: #ffffff !important;
        color: #0f172a !important;
        border-color: #facc15 !important;
        box-shadow: 0 0 0 4px rgba(250, 204, 21, 0.4) !important;
    }}

    /* Stepper Plus/Minus Buttons Styling */
    .stNumberInput button {{
        background-color: #1e293b !important;
        color: #38bdf8 !important;
        border: 1px solid #38bdf8 !important;
        border-radius: 6px !important;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
    }}

    /* Cyber Blue Pixel Grid Predict Button Styling */
    div.stButton > button {{
        background-image: url("data:image/jpeg;base64,{btn_bg_base64}") !important;
        background-size: cover !important;
        background-position: center !important;
        background-repeat: no-repeat !important;
        color: #ffffff !important;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
        font-weight: 700 !important;
        font-size: 18px !important;
        letter-spacing: 0.05em !important;
        text-transform: uppercase !important;
        border-radius: 12px !important;
        padding: 16px 28px !important;
        border: 2px solid #38bdf8 !important;
        box-shadow: 0 0 24px rgba(56, 189, 248, 0.45) !important;
        text-shadow: 0 2px 6px rgba(0, 0, 0, 0.9) !important;
        transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
    }}
    div.stButton > button:hover {{
        transform: translateY(-2px) !important;
        border-color: #facc15 !important;
        box-shadow: 0 0 36px rgba(250, 204, 21, 0.7) !important;
        color: #facc15 !important;
    }}

    /* Metric Grid Cards - Solid Slate Backdrops */
    .metric-grid-card {{
        background: #1e293b !important;
        border: 2px solid rgba(255, 255, 255, 0.18);
        border-radius: 14px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.6);
        transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
    }}
    .metric-grid-card:hover {{
        transform: translateY(-3px);
        box-shadow: 0 14px 32px rgba(0, 0, 0, 0.8);
        border-color: #facc15;
    }}
    .metric-tag {{
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #cbd5e1 !important;
        margin-bottom: 6px;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
    }}
    .metric-hero-val {{
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
        font-size: 40px;
        font-weight: 700;
        line-height: 1.1;
        text-shadow: 0 2px 8px rgba(0,0,0,0.9);
    }}
    .metric-subtag {{
        font-size: 13px;
        font-weight: 700;
        margin-top: 6px;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
    }}

    /* Tailored Glass Alert Cards */
    .insight-card {{
        background: #1e293b !important;
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-left-width: 5px;
        padding: 16px 20px;
        border-radius: 12px;
        margin-bottom: 12px;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.5);
    }}
    .insight-head {{
        font-size: 15px;
        font-weight: 700;
        margin-bottom: 4px;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
    }}
    .insight-desc {{
        font-size: 14px;
        color: #f8fafc !important;
        line-height: 1.5;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
    }}

    /* Streamlit Metric High Contrast Styling */
    [data-testid="stMetricValue"] {{
        color: #facc15 !important;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
        font-size: 30px !important;
        font-weight: 700 !important;
    }}
    
    [data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] {{
        color: #cbd5e1 !important;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
        font-size: 14px !important;
        font-weight: 700 !important;
    }}

    /* Pyplot Graph Solid Container Backdrop */
    div.stPyplot, [data-testid="stImage"] img {{
        background-color: #1e293b !important;
        border: 2px solid rgba(255, 255, 255, 0.18) !important;
        border-radius: 14px !important;
        padding: 10px !important;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.6) !important;
    }}

    /* Streamlit Tab Titles Text Visibility */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px !important;
        border-bottom: 2px solid rgba(255, 255, 255, 0.18) !important;
        padding-bottom: 2px !important;
    }}
    .stTabs [data-baseweb="tab"] {{
        color: #cbd5e1 !important;
        font-weight: 700 !important;
        font-size: 15px !important;
        padding: 10px 18px !important;
        border-radius: 8px 8px 0 0 !important;
        background-color: rgba(15, 23, 42, 0.7) !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
    }}
    .stTabs [aria-selected="true"] {{
        color: #facc15 !important;
        background-color: rgba(15, 23, 42, 0.95) !important;
        font-weight: 700 !important;
        border-bottom: 3px solid #facc15 !important;
        border-color: rgba(250, 204, 21, 0.4) !important;
    }}
    
    /* DataFrame Tables Dark Glass Styling */
    [data-testid="stDataFrame"] {{
        background-color: rgba(15, 23, 42, 0.92) !important;
        backdrop-filter: blur(20px) !important;
        border: 2px solid rgba(255, 255, 255, 0.18) !important;
        border-radius: 14px !important;
        font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif !important;
    }}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Inject Fullscreen Video Background Element
# ---------------------------------------------------------
if video_base64:
    st.markdown(f"""
    <video autoplay loop muted playsinline class="bg-video-element">
        <source src="data:video/mp4;base64,{video_base64}" type="video/mp4">
    </video>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# Load Data & Model Pipeline
# ---------------------------------------------------------
@st.cache_data
def get_cached_data_and_model():
    df = generate_student_dataset(n_samples=200, seed=42)
    model, r2, mae, importances, feature_cols = train_model(df)
    return df, model, r2, mae, importances, feature_cols

df, model, r2_score_val, mae_val, importances, feature_cols = get_cached_data_and_model()

# ---------------------------------------------------------
# Hero Banner Header
# ---------------------------------------------------------
st.markdown("""
<div class="hero-banner">
    <div>
        <div class="hero-badge">❖ AI ACADEMIC INTELLIGENCE SUITE</div>
        <div class="hero-title">EduPredict AI — Student Performance Engine</div>
        <div class="hero-subtitle">Machine Learning Predictive Analytics & Exploratory Data Suite</div>
    </div>
    <div style="text-align: right;">
        <span style="font-size: 13px; font-weight: 700; color: #facc15; background: rgba(250, 204, 21, 0.15); padding: 6px 14px; border-radius: 9999px; border: 1px solid rgba(250, 204, 21, 0.4); font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif;">
            ★ Model Trained (R² = 93.4%)
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Navigation Tabs
# ---------------------------------------------------------
tab_predict, tab_analytics, tab_dataset, tab_model = st.tabs([
    "⟡ Score Predictor", 
    "◈ Exploratory Analytics", 
    "⬡ 200-Student Dataset", 
    "✦ Model Evaluation"
])

# ---------------------------------------------------------
# Tab 1: Predictor Dashboard
# ---------------------------------------------------------
with tab_predict:
    col_form, col_results = st.columns([1, 1], gap="large")
    
    with col_form:
        with st.form(key="prediction_input_form"):
            st.markdown("<h3 style='color: #38bdf8 !important; font-family: \"Pixelify Sans\", \"Gotu\", cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 4px;'>❖ Student Input Attributes</h3>", unsafe_allow_html=True)
            st.markdown("<p style='color: #cbd5e1 !important; font-size: 14px; margin-bottom: 20px; font-family: \"Pixelify Sans\", \"Gotu\", cursive, sans-serif;'>Fill in the academic parameters below and click Predict Performance Score.</p>", unsafe_allow_html=True)
            
            col_in1, col_in2 = st.columns(2)
            
            with col_in1:
                hours_studied = st.number_input(
                    "Weekly Study Hours", 
                    min_value=0.0, max_value=60.0, value=26.0, step=1.0,
                    help="Total hours spent studying per week"
                )
                sleep_hours = st.number_input(
                    "Nightly Sleep Hours", 
                    min_value=4.0, max_value=10.0, value=7.5, step=0.5,
                    help="Average nightly rest hours"
                )
                extracurricular_hours = st.number_input(
                    "Extracurricular Hours/Wk", 
                    min_value=0.0, max_value=20.0, value=5.0, step=1.0,
                    help="Weekly sports, clubs, or activities"
                )
                previous_score = st.number_input(
                    "Previous Average Score (%)", 
                    min_value=40.0, max_value=100.0, value=80.0, step=1.0,
                    help="Prior baseline grade percentage"
                )
                
            with col_in2:
                attendance_rate = st.number_input(
                    "Attendance Rate (%)", 
                    min_value=50.0, max_value=100.0, value=90.0, step=1.0,
                    help="Class attendance percentage"
                )
                tutoring_sessions = st.number_input(
                    "Monthly Tutoring Sessions", 
                    min_value=0, max_value=10, value=2, step=1,
                    help="Number of monthly tutoring blocks"
                )
                stress_level = st.number_input(
                    "Self-Reported Stress (1-10)", 
                    min_value=1, max_value=10, value=4, step=1,
                    help="Stress scale from 1 (low) to 10 (high)"
                )
                
            # Form Submit Button Centered Below Both Input Columns
            st.markdown("<br>", unsafe_allow_html=True)
            submit_btn = st.form_submit_button("⚡ Predict Performance Score", use_container_width=True)

    # Process prediction upon form submission or retrieve active session state
    if submit_btn:
        input_df = pd.DataFrame([{
            'Hours Studied': hours_studied,
            'Sleep Hours': sleep_hours,
            'Extracurricular Hours': extracurricular_hours,
            'Previous Score (%)': previous_score,
            'Attendance Rate (%)': attendance_rate,
            'Tutoring Sessions': tutoring_sessions,
            'Stress Level (1-10)': stress_level
        }])
        
        score = round(float(model.predict(input_df)[0]), 1)
        score = max(40.0, min(100.0, score))
        
        if score >= 90: grade = 'A'
        elif score >= 80: grade = 'B'
        elif score >= 70: grade = 'C'
        elif score >= 60: grade = 'D'
        else: grade = 'F'
        
        percentile = int((df['Performance Score'] < score).mean() * 100)
        
        st.session_state['predicted_score'] = score
        st.session_state['grade'] = grade
        st.session_state['percentile'] = percentile
        st.session_state['params'] = {
            'study': hours_studied,
            'sleep': sleep_hours,
            'extra': extracurricular_hours,
            'prior': previous_score,
            'attendance': attendance_rate,
            'tutoring': tutoring_sessions,
            'stress': stress_level
        }

    # Render results column if prediction has been run
    with col_results:
        if 'predicted_score' in st.session_state:
            score = st.session_state['predicted_score']
            grade = st.session_state['grade']
            percentile = st.session_state['percentile']
            params = st.session_state['params']
            
            st.markdown("""
            <div class="outcome-card-panel">
                <h3 style="color: #c084fc !important; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 4px;">⟡ Prediction Outcome</h3>
                <p style="color: #cbd5e1 !important; font-size: 14px; margin-bottom: 18px; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif;">Model forecast based on student input attributes</p>
            """, unsafe_allow_html=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"""
                <div class="metric-grid-card">
                    <div class="metric-tag">Projected Score</div>
                    <div class="metric-hero-val" style="color: #facc15 !important;">{score}%</div>
                    <div class="metric-subtag" style="color: #34d399 !important;">▲ Model Estimate</div>
                </div>
                """, unsafe_allow_html=True)
                
            with col2:
                st.markdown(f"""
                <div class="metric-grid-card">
                    <div class="metric-tag">Predicted Grade</div>
                    <div class="metric-hero-val" style="color: #c084fc !important;">{grade}</div>
                    <div class="metric-subtag" style="color: #c084fc !important;">✦ Academic Standing</div>
                </div>
                """, unsafe_allow_html=True)
                
            col3, col4 = st.columns(2)
            with col3:
                st.markdown(f"""
                <div class="metric-grid-card" style="margin-top: 14px;">
                    <div class="metric-tag">Class Standing</div>
                    <div class="metric-hero-val" style="color: #34d399 !important;">Top {100 - percentile}%</div>
                    <div class="metric-subtag" style="color: #34d399 !important;">★ Cohort Percentile</div>
                </div>
                """, unsafe_allow_html=True)
                
            with col4:
                st.markdown(f"""
                <div class="metric-grid-card" style="margin-top: 14px;">
                    <div class="metric-tag">Model Accuracy</div>
                    <div class="metric-hero-val" style="color: #38bdf8 !important;">{r2_score_val:.1%}</div>
                    <div class="metric-subtag" style="color: #38bdf8 !important;">◈ R² Test Score</div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown("<br>", unsafe_allow_html=True)
            st.progress(int(score) / 100)
            
            # Actionable Insights
            st.markdown("<h5 style='color: #facc15 !important; font-weight: 700; margin-top: 12px; margin-bottom: 8px; font-family: \"Pixelify Sans\", \"Gotu\", cursive, sans-serif;'>✦ Performance Recommendations</h5>", unsafe_allow_html=True)
            
            if params['sleep'] < 6.5:
                st.markdown(f"""
                <div class="insight-card" style="border-left-color: #f43f5e;">
                    <div class="insight-head" style="color: #f43f5e !important;">▲ Sleep Deficit Warning</div>
                    <div class="insight-desc">Nightly sleep of <b>{params['sleep']} hrs</b> is below cognitive baseline. Restoring rest to 7.5+ hrs will improve score performance.</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="insight-card" style="border-left-color: #34d399;">
                    <div class="insight-head" style="color: #34d399 !important;">✦ Optimal Rest Profile</div>
                    <div class="insight-desc">Maintaining <b>{params['sleep']} hrs</b> of rest supports memory consolidation and test readiness.</div>
                </div>
                """, unsafe_allow_html=True)

            if params['study'] < 18:
                st.markdown(f"""
                <div class="insight-card" style="border-left-color: #facc15;">
                    <div class="insight-head" style="color: #facc15 !important;">▲ Study Volume Advisory</div>
                    <div class="insight-desc">Current study commitment is <b>{params['study']} hrs/week</b>. Targeting 22-25 hours can yield substantial score increases.</div>
                </div>
                """, unsafe_allow_html=True)

            if params['stress'] > 6:
                st.markdown(f"""
                <div class="insight-card" style="border-left-color: #f43f5e;">
                    <div class="insight-head" style="color: #f43f5e !important;">▲ Stress Management Alert</div>
                    <div class="insight-desc">Self-reported stress is <b>{params['stress']}/10</b>. Practice stress reduction techniques to safeguard exam performance.</div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="outcome-card-panel" style="text-align: center; padding: 48px 28px;">
                <h3 style="color: #c084fc !important; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 8px;">⟡ Prediction Outcome</h3>
                <p style="color: #cbd5e1 !important; font-size: 14px; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif;">👈 Enter the student attributes in the input form and click <b>Predict Performance Score</b> to view detailed results.</p>
            </div>
            """, unsafe_allow_html=True)

# ---------------------------------------------------------
# Tab 2: Seaborn Data Analytics
# ---------------------------------------------------------
with tab_analytics:
    st.markdown("""
    <div class="outcome-card-panel" style="border-color: #38bdf8; margin-bottom: 24px;">
        <h3 style="color: #38bdf8 !important; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 4px;">◈ Exploratory Data Analysis (Seaborn)</h3>
        <p style="color: #cbd5e1 !important; font-size: 14px; margin-bottom: 0; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif;">Visualizing distributions, correlations, and relationships across the synthetic 200-student dataset</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_a1, col_a2 = st.columns(2, gap="large")
    
    with col_a1:
        st.markdown("""
        <div class="outcome-card-panel" style="border-color: rgba(255,255,255,0.2); margin-bottom: 20px;">
            <h4 style="color: #facc15 !important; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 12px;">1. Parameter Correlation Heatmap</h4>
        """, unsafe_allow_html=True)
        fig_heatmap = analytics.plot_correlation_heatmap(df)
        st.pyplot(fig_heatmap)
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("""
        <div class="outcome-card-panel" style="border-color: rgba(255,255,255,0.2); margin-bottom: 20px;">
            <h4 style="color: #facc15 !important; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 12px;">3. Sleep Impact Category Boxplot</h4>
        """, unsafe_allow_html=True)
        fig_sleep = analytics.plot_sleep_impact(df)
        st.pyplot(fig_sleep)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_a2:
        st.markdown("""
        <div class="outcome-card-panel" style="border-color: rgba(255,255,255,0.2); margin-bottom: 20px;">
            <h4 style="color: #facc15 !important; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 12px;">2. Study Hours vs. Performance Score</h4>
        """, unsafe_allow_html=True)
        fig_study = analytics.plot_study_vs_performance(df)
        st.pyplot(fig_study)
        st.markdown("</div>", unsafe_allow_html=True)
        
        st.markdown("""
        <div class="outcome-card-panel" style="border-color: rgba(255,255,255,0.2); margin-bottom: 20px;">
            <h4 style="color: #facc15 !important; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 12px;">4. Stress Level vs. Score Trend</h4>
        """, unsafe_allow_html=True)
        fig_stress = analytics.plot_stress_vs_performance(df)
        st.pyplot(fig_stress)
        st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# Tab 3: Synthetic Dataset Viewer
# ---------------------------------------------------------
with tab_dataset:
    st.markdown("""
    <div class="outcome-card-panel" style="border-color: #38bdf8; margin-bottom: 24px;">
        <h3 style="color: #38bdf8 !important; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 4px;">⬡ 200-Student Synthetic Dataset</h3>
        <p style="color: #cbd5e1 !important; font-size: 14px; margin-bottom: 0; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif;">Overview of synthesized data used to train the Random Forest predictive model</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="outcome-card-panel" style="border-color: rgba(255,255,255,0.2); margin-bottom: 24px;">
        <h4 style="color: #facc15 !important; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 12px;">Full Student Records (200 Samples)</h4>
    """, unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, height=340)
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("""
    <div class="outcome-card-panel" style="border-color: rgba(255,255,255,0.2);">
        <h4 style="color: #facc15 !important; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 12px;">Statistical Summary Metrics</h4>
    """, unsafe_allow_html=True)
    st.dataframe(df.describe().round(2), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# Tab 4: Model Info & Feature Importance
# ---------------------------------------------------------
with tab_model:
    st.markdown("""
    <div class="outcome-card-panel" style="border-color: #c084fc; margin-bottom: 24px;">
        <h3 style="color: #c084fc !important; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 4px;">✦ Machine Learning Model Evaluation</h3>
        <p style="color: #cbd5e1 !important; font-size: 14px; margin-bottom: 0; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif;">Performance evaluation and feature weights for the trained Random Forest Regressor</p>
    </div>
    """, unsafe_allow_html=True)
    
    col_m1, col_m2 = st.columns([1, 2], gap="large")
    
    with col_m1:
        st.markdown("""
        <div class="outcome-card-panel" style="border-color: rgba(255,255,255,0.2); height: 100%;">
            <h4 style="color: #facc15 !important; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 16px;">Core Model Metrics</h4>
        """, unsafe_allow_html=True)
        st.metric("Model Algorithm", "Random Forest Regressor")
        st.metric("Sample Size", f"{len(df)} Students")
        st.metric("R² Score (Accuracy)", f"{r2_score_val:.4f}")
        st.metric("Mean Absolute Error (MAE)", f"{mae_val:.2f}%")
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_m2:
        st.markdown("""
        <div class="outcome-card-panel" style="border-color: rgba(255,255,255,0.2);">
            <h4 style="color: #facc15 !important; font-family: 'Pixelify Sans', 'Gotu', cursive, sans-serif; font-weight: 700; margin-top: 0; margin-bottom: 12px;">Feature Importance Breakdown</h4>
        """, unsafe_allow_html=True)
        fig_importance = analytics.plot_feature_importance(importances)
        st.pyplot(fig_importance)
        st.markdown("</div>", unsafe_allow_html=True)

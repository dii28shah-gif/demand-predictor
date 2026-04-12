import streamlit as st

def apply_custom_css():
    st.markdown("""
<style>
    /* Base App Styling matching the reference image */
    .stApp {
        background-color: #12141c;
        color: #d1d5db;
        font-family: 'Segoe UI', Inter, sans-serif;
    }
    
    /* Sidebar matching image */
    section[data-testid="stSidebar"] {
        background-color: #1a1c23;
        border-right: 1px solid #2d303b;
    }
    
    /* Glass cards mimicking the FORECAST CHART and FORECAST TABLE containers */
    .glass-card {
        background-color: #1f222d;
        border: 1px solid #2d303b;
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 20px;
        color: #f3f4f6;
    }
    
    /* Custom button styling mimicking the purple 'Generate Forecast' */
    div.stButton > button:first-child {
        background: linear-gradient(90deg, #6c5ce7 0%, #8e44ad 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
        letter-spacing: 0.5px;
        box-shadow: 0 4px 14px 0 rgba(108, 92, 231, 0.39);
        transition: all 0.3s ease;
    }
    div.stButton > button:first-child:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(108, 92, 231, 0.5);
    }
    
    /* Headers matching image */
    h1, h2, h3, h4 {
        color: #ffffff !important;
        font-family: 'Segoe UI', Inter, sans-serif;
    }
    
    /* Custom text for headers like FORECAST PARAMETERS */
    .section-header {
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 1px;
        color: #9ca3af;
        text-transform: uppercase;
        margin-bottom: 15px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    
    /* Hide top padding and default UI */
    .css-18e3th9 { padding-top: 1rem; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
    """, unsafe_allow_html=True)

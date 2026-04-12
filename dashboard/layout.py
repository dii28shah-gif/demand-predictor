import streamlit as st

def generate_sidebar_menu():
    st.sidebar.markdown("""
    <div style="font-size: 1.2rem; font-weight: 700; color: white; display: flex; align-items: center; gap: 10px; margin-bottom: 20px;">
        <div style="width: 25px; height: 25px; background: linear-gradient(135deg, #6c5ce7, #8e44ad); border-radius: 6px; display: flex; justify-content: center; align-items: center;">📈</div>
        DemandForecaster<br><span style="font-size: 0.7rem; color: #9ca3af; font-weight: 400;">AI &middot; MLOPS &middot; V1.0</span>
    </div>
    """, unsafe_allow_html=True)
    
    # We use a radio button styled to look like the menu
    menu_items = [
        "Dashboard", "Pipeline Status", 
        "Train Models", "Forecasts", 
        "Scenario Sim", "AI Insights", 
        "API Docs", "Metrics"
    ]
    
    # Normally we'd use streamlit-option-menu for the exact UI, but we'll use radio here.
    choice = st.sidebar.radio("Navigation", menu_items, index=3) # Forecasts active by default
    return choice
    
def display_forecast_table(df):
    # Style the dataframe similarly to the image
    st.dataframe(
        df.style.set_properties(**{
            'background-color': '#1f222d',
            'color': '#d1d5db',
            'border-color': '#2d303b'
        }),
        use_container_width=True,
        hide_index=True
    )

import plotly.graph_objects as go
import pandas as pd

def build_forecast_chart(q_agg: pd.DataFrame):
    """
    Builds the specific Forecast Chart from the image, featuring blue neon lines with dots
    and P10, P50, P90 legends.
    """
    fig = go.Figure()
    
    # Custom colors mimicking the image
    line_color = '#6c5ce7'
    fill_color = 'rgba(108, 92, 231, 0.1)'
    
    # P90
    fig.add_trace(go.Scatter(
        name='P90', x=q_agg["DATE"], y=q_agg["P90"], 
        mode='lines+markers', line=dict(color=line_color, width=2),
        marker=dict(size=6, color='#1f222d', line=dict(color=line_color, width=2))
    ))
    
    # P50 (Median)
    fig.add_trace(go.Scatter(
        name='P50 (Median)', x=q_agg["DATE"], y=q_agg["P50"], 
        mode='lines+markers', line=dict(color='#00cec9', width=3),
        marker=dict(size=6, color='#1f222d', line=dict(color='#00cec9', width=2))
    ))
    
    # P10
    fig.add_trace(go.Scatter(
        name='P10', x=q_agg["DATE"], y=q_agg["P10"], 
        mode='lines+markers', line=dict(color=line_color, width=2),
        marker=dict(size=6, color='#1f222d', line=dict(color=line_color, width=2)),
        fill='tonexty', fillcolor=fill_color
    ))
    
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        hovermode="x unified",
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(showgrid=True, gridcolor='#2d303b', color='#9ca3af'),
        yaxis=dict(showgrid=True, gridcolor='#2d303b', color='#9ca3af', title="Demand Units"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(color='#d1d5db'))
    )
    
    return fig

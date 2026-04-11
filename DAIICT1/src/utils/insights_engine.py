"""
AI Insights Engine:
  - LLM-powered demand explanations
  - Trend analysis narratives
  - Business recommendations
  - SHAP-based explainability
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from src.utils.config import settings


class InsightsEngine:
    """Generate AI-powered insights from forecasts and features."""

    def __init__(self):
        self.llm_cfg = settings.llm
        self._client = None

    def _get_llm_client(self):
        """Lazy-init the OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(api_key=self.llm_cfg.api_key)
            except Exception as e:
                logger.warning("LLM client init failed: {}", e)
        return self._client

    # ──────────────────────────────────────────
    # SHAP Explainability
    # ──────────────────────────────────────────
    def compute_shap_values(
        self,
        model,
        X: pd.DataFrame,
        max_samples: int = 100,
    ) -> Dict[str, Any]:
        """
        Compute SHAP values for a tree-based model.
        Returns feature importance summary.
        """
        try:
            import shap

            # Sample if too large
            if len(X) > max_samples:
                X_sample = X.sample(max_samples, random_state=42)
            else:
                X_sample = X

            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)

            # Mean absolute SHAP
            mean_abs = np.abs(shap_values).mean(axis=0)
            importance = pd.DataFrame({
                "feature": X.columns.tolist(),
                "mean_abs_shap": mean_abs,
            }).sort_values("mean_abs_shap", ascending=False)

            top_features = importance.head(10).to_dict("records")
            logger.info("SHAP analysis complete — top feature: {}", top_features[0]["feature"])

            return {
                "top_features": top_features,
                "shap_values": shap_values.tolist() if isinstance(shap_values, np.ndarray) else None,
            }
        except Exception as e:
            logger.error("SHAP computation failed: {}", e)
            return {"error": str(e)}

    # ──────────────────────────────────────────
    # LLM-based Insights
    # ──────────────────────────────────────────
    def generate_demand_explanation(
        self,
        forecast_df: pd.DataFrame,
        feature_importance: Optional[List[Dict]] = None,
        context: Optional[Dict] = None,
    ) -> str:
        """Generate an LLM-powered explanation of the demand forecast."""
        # Build a concise summary for the LLM
        summary = self._build_forecast_summary(forecast_df)

        prompt = f"""You are an expert demand forecasting analyst. Analyze the following forecast data and provide:

1. **Demand Outlook**: A clear summary of the forecasted demand trend
2. **Key Drivers**: What factors are likely driving the forecast
3. **Risk Assessment**: Identify potential risks (P10 vs P90 spread)
4. **Business Recommendations**: Actionable advice for inventory and supply chain

## Forecast Summary
{summary}
"""
        if feature_importance:
            top_5 = feature_importance[:5]
            prompt += f"\n## Top Demand Drivers (by importance)\n{json.dumps(top_5, indent=2)}\n"

        if context:
            prompt += f"\n## Additional Context\n{json.dumps(context, indent=2)}\n"

        return self._call_llm(prompt)

    def generate_trend_insights(
        self,
        trends_df: pd.DataFrame,
        forecast_df: pd.DataFrame,
    ) -> str:
        """Generate insights about trend data and its impact."""
        trend_summary = {}
        if not trends_df.empty:
            for col in trends_df.columns:
                if col.startswith("trend_"):
                    trend_summary[col] = {
                        "current": float(trends_df[col].iloc[-1]) if len(trends_df) > 0 else 0,
                        "avg": float(trends_df[col].mean()),
                        "trend": "rising" if trends_df[col].iloc[-1] > trends_df[col].mean() else "falling",
                    }

        prompt = f"""As a market trends analyst, analyze these search trend patterns and their relationship to demand forecasts:

## Search Trends
{json.dumps(trend_summary, indent=2)}

## Forecast Range
- P10 (pessimistic): {forecast_df['p10'].mean():.1f}
- P50 (median): {forecast_df['p50'].mean():.1f}  
- P90 (optimistic): {forecast_df['p90'].mean():.1f}

Provide:
1. Trend interpretation
2. Demand correlation insights
3. Leading indicator signals
4. Strategic recommendations
"""
        return self._call_llm(prompt)

    def generate_scenario_analysis(
        self,
        scenario_results: Dict[str, Any],
    ) -> str:
        """Generate analysis of scenario simulation results."""
        prompt = f"""As a supply chain strategist, analyze these scenario simulation results:

## Scenario: {scenario_results.get('scenario_name', 'Unknown')}
## Parameters: {json.dumps(scenario_results.get('scenario_params', {}), indent=2)}
## Impact:
{json.dumps(scenario_results.get('impact', {}), indent=2)}

Provide:
1. Impact assessment
2. Mitigation strategies
3. Opportunity identification
4. Action plan with priorities
"""
        return self._call_llm(prompt)

    # ──────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────
    @staticmethod
    def _build_forecast_summary(df: pd.DataFrame) -> str:
        """Create a text summary of forecast data."""
        lines = []
        if "point_forecast" in df.columns:
            lines.append(f"  Forecast horizon: {len(df)} periods")
            lines.append(f"  Avg point forecast: {df['point_forecast'].mean():.1f}")
            lines.append(f"  Min: {df['point_forecast'].min():.1f}")
            lines.append(f"  Max: {df['point_forecast'].max():.1f}")
        if "p10" in df.columns:
            lines.append(f"  P10 avg: {df['p10'].mean():.1f}")
        if "p90" in df.columns:
            lines.append(f"  P90 avg: {df['p90'].mean():.1f}")
            uncertainty = (df["p90"].mean() - df.get("p10", df["point_forecast"]).mean())
            lines.append(f"  Uncertainty spread (P90-P10): {uncertainty:.1f}")
        return "\n".join(lines)

    def _call_llm(self, prompt: str) -> str:
        """Call the LLM with fallback to rule-based generation."""
        client = self._get_llm_client()
        if client is None:
            return self._rule_based_fallback(prompt)

        try:
            response = client.chat.completions.create(
                model=self.llm_cfg.model,
                messages=[
                    {"role": "system", "content": "You are an expert demand forecasting and supply chain analyst. Provide concise, actionable insights."},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=self.llm_cfg.max_tokens,
                temperature=0.7,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.warning("LLM call failed: {} — using rule-based fallback", e)
            return self._rule_based_fallback(prompt)

    @staticmethod
    def _rule_based_fallback(prompt: str) -> str:
        """Generate insights without an LLM (template-based)."""
        return (
            "## AI Insights (Rule-Based)\n\n"
            "**Demand Outlook**: Based on the historical patterns and current indicators, "
            "demand is expected to follow seasonal trends with moderate variability.\n\n"
            "**Key Observations**:\n"
            "- Lag features and rolling averages are the strongest predictors\n"
            "- Seasonal patterns show clear weekly/yearly cycles\n"
            "- Price sensitivity is moderate — consider dynamic pricing strategies\n\n"
            "**Recommendations**:\n"
            "1. Maintain safety stock at P90 levels for critical SKUs\n"
            "2. Monitor weather forecasts for demand-sensitive categories\n"
            "3. Review pricing strategy if price_relative deviates >5% from mean\n"
            "4. Set up alerts for demand drift (PSI > 0.2)\n\n"
            "*Note: Connect an LLM API key for more detailed, context-specific insights.*"
        )

"""
Translates a predicted risk label into a maintenance recommendation.
Deliberately a thin wrapper around config.RECOMMENDATIONS — recommendation
text is edited in one place (config.py), not scattered across pages.
"""

from . import config


def get_recommendation(risk_label: str) -> dict:
    return config.RECOMMENDATIONS.get(
        risk_label,
        {
            "action": "Unknown risk category",
            "detail": "No recommendation is defined for this label.",
            "urgency": "Unknown",
        },
    )

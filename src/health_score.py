"""
Equipment health score: a reproducible 0-100 number derived directly from
the model's class probabilities. Higher = healthier.

Formula (weights live in config.HEALTH_SCORE_WEIGHTS, not hardcoded here):

    health_score = 100 * sum( P(class) * weight(class) for class in classes )

With the default weights (Low=1.0, Medium=0.5, High=0.0), this is a
probability-weighted "healthiness" score: probability mass on Low
contributes full health, Medium contributes half, High contributes none.
This is NOT an arbitrary visual number — it is fully determined by the
model's own probability output and the documented weights above, so the
same input always produces the same score.
"""

from . import config


def compute_health_score(probabilities: dict) -> float:
    """probabilities: {"Low": p, "Medium": p, "High": p} from the model."""
    score = sum(
        probabilities.get(cls, 0.0) * config.HEALTH_SCORE_WEIGHTS.get(cls, 0.0)
        for cls in config.CLASS_ORDER
    )
    return round(100 * score, 1)


def health_band(score: float) -> str:
    """A coarse qualitative band for display purposes only — the underlying
    number (not this band) is what should be quoted/compared."""
    if score >= 70:
        return "Healthy"
    elif score >= 40:
        return "Degrading"
    return "Critical"

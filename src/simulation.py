"""
Live Simulation logic. IMPORTANT: this replays REAL, HISTORICAL C-MAPSS
observations for a selected test engine, cycle by cycle — it does not
generate synthetic sensor data. It exists to demonstrate the predictive-
maintenance workflow over time, using the exact same services the main
dashboard uses (no duplicated prediction/health/recommendation logic).
"""

from dataclasses import dataclass

from .model_service import get_model_service
from .health_score import compute_health_score, health_band
from .recommendations import get_recommendation


@dataclass
class SimulationStep:
    cycle: int
    sensor_readings: dict
    risk_label: str
    probabilities: dict
    health_score: float
    health_band: str
    recommendation: dict
    risk_changed: bool


class EngineSimulation:
    """
    Wraps one engine's real historical rows (already engineered with
    rolling-window features, exactly as at training time) and exposes
    them as a sequential playback.
    """

    def __init__(self, engine_rows_df, sensor_columns):
        self.rows = engine_rows_df.sort_values("time_cycles").reset_index(drop=True)
        self.sensor_columns = sensor_columns
        self.service = get_model_service()
        self._last_risk_label = None

    def __len__(self):
        return len(self.rows)

    def step(self, index: int) -> SimulationStep:
        if index < 0 or index >= len(self.rows):
            raise IndexError("Simulation index out of range")

        row = self.rows.iloc[[index]]
        result = self.service.predict_one(row)

        score = compute_health_score(result.probabilities)
        band = health_band(score)
        recommendation = get_recommendation(result.risk_label)

        risk_changed = (
            self._last_risk_label is not None
            and self._last_risk_label != result.risk_label
        )
        self._last_risk_label = result.risk_label

        sensor_readings = {
            col: float(row.iloc[0][col]) for col in self.sensor_columns
        }

        return SimulationStep(
            cycle=int(row.iloc[0]["time_cycles"]),
            sensor_readings=sensor_readings,
            risk_label=result.risk_label,
            probabilities=result.probabilities,
            health_score=score,
            health_band=band,
            recommendation=recommendation,
            risk_changed=risk_changed,
        )

    def reset(self):
        self._last_risk_label = None

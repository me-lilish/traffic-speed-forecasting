"""Central configuration: dataset paths, target column, feature lists, split ratios.

Everything that would otherwise be hardcoded lives here so the pipeline can be
pointed at a different CSV / target without touching the source.
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


@dataclass
class DatasetConfig:
    name: str
    csv_path: Path
    target: str
    timestamp_col: str
    numeric_features: list = field(default_factory=list)
    categorical_features: list = field(default_factory=list)
    # Columns explicitly excluded from X, with the reason (leakage / identifiers).
    excluded: dict = field(default_factory=dict)
    unit: str = "km/h"
    citation: str = ""

    @property
    def unit_short(self) -> str:
        """Axis/label unit. Undocumented units are shown as 'units' rather than guessed."""
        return self.unit if self.unit == "km/h" else "units"


DATASETS = {
    "A": DatasetConfig(
        name="Smart Mobility Traffic Dataset (Ziya, Kaggle)",
        csv_path=ROOT / "data" / "raw" / "A" / "smart_mobility_dataset.csv",
        target="Traffic_Speed_kmh",
        timestamp_col="Timestamp",
        numeric_features=[
            "Vehicle_Count",
            "Road_Occupancy_%",
            "Accident_Report",
            "Sentiment_Score",
            "Ride_Sharing_Demand",
            "Parking_Availability",
            "Emission_Levels_g_km",
            "Energy_Consumption_L_h",
        ],
        categorical_features=["Traffic_Light_State", "Weather_Condition"],
        excluded={
            "Traffic_Speed_kmh": "target",
            "Traffic_Condition": "derived from speed/density/occupancy per dataset docs -> target leakage",
            "Latitude": "random points across a bounding box, not repeated sensor sites (see EDA)",
            "Longitude": "random points across a bounding box, not repeated sensor sites (see EDA)",
        },
        unit="km/h",
        citation="Ziya (2025). Smart Mobility Traffic Dataset. Kaggle. "
        "https://www.kaggle.com/datasets/ziya07/smart-mobility-traffic-dataset",
    ),
    "B": DatasetConfig(
        name="Traffic Speed Prediction (Sravan Satapathi, Kaggle)",
        csv_path=ROOT / "data" / "raw" / "B" / "Dataset.csv",
        target="Speed_Avg",
        timestamp_col="Timestamp",
        numeric_features=["Volume"],
        categorical_features=[],
        excluded={
            "Speed_Avg": "target",
            "Hour_Of_Day": "inconsistent with Timestamp (rounded hour); re-derived from Timestamp instead",
            "Day_Of_Week": "re-derived from Timestamp instead",
        },
        unit="unspecified (likely km/h or mph; not documented)",
        citation="Sravan Satapathi (2025). Traffic Speed Prediction. Kaggle. "
        "https://www.kaggle.com/datasets/sravansatapathi/traffic-speed-prediction",
    ),
}

TRAIN_FRAC, VAL_FRAC = 0.70, 0.15  # test = remaining 0.15

OUT = ROOT / "outputs"
PLOTS, METRICS, PREDS = OUT / "plots", OUT / "metrics", OUT / "predictions"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

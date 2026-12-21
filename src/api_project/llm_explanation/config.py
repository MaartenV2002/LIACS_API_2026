from dataclasses import dataclass
from typing import Literal


@dataclass
class PipelineConfig:
    # Connected region detection
    high_threshold: float = 0.65
    min_region_pixels: int = 20

    # Important frequency bands
    band_importance_threshold: float = 0.55
    min_band_mels: int = 3

    # Sustained vs localized detection
    broad_threshold: float = 0.35
    sustained_broad_coverage: float = 0.90
    sustained_high_coverage: float = 0.70
    sustained_min_connected_duration: float = 0.20

    # Region selection
    max_regions: int = 2
    max_bands: int = 1
    context_s: float = 0.20

    # Focus audio creation
    separator_s: float = 0.25
    gain_db_selected: float = 6.0
    gain_db_elsewhere: float = -12.0

    forced_plan: Literal["localized", "sustained"] | None = None
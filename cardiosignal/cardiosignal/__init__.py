"""CardioSignal: personal-baseline multisignal cardiovascular anomaly detection.

Research prototype. Outputs an *experimental physiological anomaly score*,
not a diagnosis or a probability of disease.
"""

__version__ = "0.1.0"

from .config import EngineConfig, FEATURES  # noqa: E402
from .engine import AnalysisResult, CardioSignalEngine, analyze  # noqa: E402

__all__ = ["EngineConfig", "FEATURES", "AnalysisResult", "CardioSignalEngine", "analyze", "__version__"]

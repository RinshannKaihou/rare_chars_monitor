"""Plug-and-play streaming rare-character and UTF-8 corruption monitor and interceptor for vLLM V1."""

from .config import MonitorConfig, load_env_config
from .detector import DEFAULT_GB_THRESHOLD, RareDetector, Result, State
from .serving import MonitorService
from .vocab import DEFAULT_MODEL_PATH, RareModel, VocabBundle, load_rare_model, load_vocab

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_GB_THRESHOLD",
    "DEFAULT_MODEL_PATH",
    "MonitorConfig",
    "MonitorService",
    "RareDetector",
    "RareModel",
    "Result",
    "State",
    "VocabBundle",
    "__version__",
    "load_env_config",
    "load_rare_model",
    "load_vocab",
]

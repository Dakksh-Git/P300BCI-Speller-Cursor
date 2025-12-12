"""
P300BCI-Speller-Cursor - Core package initialization.
"""

__version__ = "1.0.0"
__author__ = "Dakksh Gupta"

# Make key classes/functions easily importable
from .data_loader import load_bnci_subject, extract_stimulus_events, generate_epoch_iterator
from .classifier import P300Classifier, cross_validate_subject
from .mapping import stimulus_to_bin, aggregate_scores_to_direction

__all__ = [
    "load_bnci_subject",
    "extract_stimulus_events",
    "generate_epoch_iterator",
    "P300Classifier",
    "cross_validate_subject",
    "stimulus_to_bin",
    "aggregate_scores_to_direction",
]

"""
Pytest configuration for P300 cursor control tests.
"""

import pytest
import numpy as np


@pytest.fixture
def random_seed():
    """Set random seed for reproducible tests."""
    np.random.seed(42)
    return 42


@pytest.fixture
def synthetic_eeg_epoch():
    """Generate a single synthetic EEG epoch."""
    n_channels = 8
    n_samples = 100
    sfreq = 128.0
    
    epoch = np.random.randn(n_channels, n_samples) * 0.5
    return epoch, sfreq


@pytest.fixture
def synthetic_eeg_epochs():
    """Generate multiple synthetic EEG epochs."""
    n_epochs = 50
    n_channels = 8
    n_samples = 100
    
    epochs = np.random.randn(n_epochs, n_channels, n_samples) * 0.5
    labels = np.random.randint(0, 2, n_epochs)
    
    return epochs, labels

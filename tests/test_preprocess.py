"""
Unit tests for preprocessing module.

Run with: pytest tests/test_preprocess.py -v
"""

import pytest
import numpy as np
from src.preprocess import (
    bandpass_filter,
    notch_filter,
    downsample,
    baseline_correction,
    preprocess_epoch
)


@pytest.fixture
def synthetic_signal():
    """Create synthetic EEG signal for testing."""
    sfreq = 256.0
    duration = 1.0
    n_channels = 4
    n_samples = int(sfreq * duration)
    
    t = np.linspace(0, duration, n_samples)
    signal = np.zeros((n_channels, n_samples))
    
    for ch in range(n_channels):
        # Low-frequency component (5 Hz - typical P300)
        signal[ch, :] = np.sin(2 * np.pi * 5 * t)
        # High-frequency noise (50 Hz - line noise)
        signal[ch, :] += 0.5 * np.sin(2 * np.pi * 50 * t)
        # Random noise
        signal[ch, :] += 0.1 * np.random.randn(n_samples)
    
    return signal, sfreq


def test_bandpass_filter_shape(synthetic_signal):
    """Test that bandpass filter preserves shape."""
    signal, sfreq = synthetic_signal
    
    filtered = bandpass_filter(signal, sfreq, l_freq=1.0, h_freq=10.0)
    
    assert filtered.shape == signal.shape


def test_bandpass_filter_reduces_noise(synthetic_signal):
    """Test that bandpass filter reduces high-frequency noise."""
    signal, sfreq = synthetic_signal
    
    # Filter out high frequencies
    filtered = bandpass_filter(signal, sfreq, l_freq=1.0, h_freq=10.0)
    
    # High-frequency content should be reduced
    # Check power spectrum (simplified)
    signal_power = np.std(signal)
    filtered_power = np.std(filtered)
    
    # Filtered signal should have less total power (removed noise)
    assert filtered_power < signal_power


def test_notch_filter_shape(synthetic_signal):
    """Test that notch filter preserves shape."""
    signal, sfreq = synthetic_signal
    
    notched = notch_filter(signal, sfreq, freqs=[50])
    
    assert notched.shape == signal.shape


def test_downsample_shape():
    """Test downsampling reduces sample count."""
    signal = np.random.randn(4, 256)  # 4 channels, 256 samples
    orig_sfreq = 256.0
    target_sfreq = 128.0
    
    downsampled = downsample(signal, orig_sfreq, target_sfreq)
    
    assert downsampled.shape[0] == 4  # Same channels
    assert downsampled.shape[1] == 128  # Half samples


def test_downsample_no_op():
    """Test that downsampling with higher target returns original."""
    signal = np.random.randn(4, 128)
    orig_sfreq = 128.0
    target_sfreq = 256.0  # Higher than original
    
    result = downsample(signal, orig_sfreq, target_sfreq)
    
    # Should return original (no upsampling)
    np.testing.assert_array_equal(result, signal)


def test_baseline_correction_removes_dc():
    """Test that baseline correction removes DC offset."""
    # Create signal with DC offset
    signal = np.ones((4, 100)) * 10.0  # DC offset of 10
    signal += np.random.randn(4, 100) * 0.1  # Small noise
    
    corrected = baseline_correction(signal, pre_tmin=-0.1, pre_tmax=0.0, sfreq=100.0)
    
    # Mean should be close to zero
    assert np.abs(np.mean(corrected)) < 1.0


def test_preprocess_epoch_pipeline(synthetic_signal):
    """Test full preprocessing pipeline."""
    signal, sfreq = synthetic_signal
    
    preprocessed, new_sfreq = preprocess_epoch(
        signal,
        sfreq,
        l_freq=0.5,
        h_freq=10.0,
        target_sfreq=128.0,
        apply_notch=True,
        apply_baseline=False
    )
    
    # Check output
    assert preprocessed.shape[0] == signal.shape[0]  # Same channels
    assert new_sfreq == 128.0
    assert preprocessed.shape[1] == 128  # Downsampled


def test_bandpass_filter_invalid_freq():
    """Test that invalid frequencies raise errors."""
    signal = np.random.randn(4, 100)
    sfreq = 100.0
    
    # l_freq must be > 0
    with pytest.raises(ValueError):
        bandpass_filter(signal, sfreq, l_freq=0.0, h_freq=10.0)
    
    # h_freq must be < Nyquist
    with pytest.raises(ValueError):
        bandpass_filter(signal, sfreq, l_freq=1.0, h_freq=60.0)


def test_preprocess_1d_signal():
    """Test preprocessing on 1D signal."""
    signal = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 256))
    sfreq = 256.0
    
    filtered = bandpass_filter(signal, sfreq, l_freq=1.0, h_freq=10.0)
    
    assert filtered.shape == signal.shape
    assert filtered.ndim == 1


if __name__ == "__main__":
    pytest.main([__file__, '-v'])

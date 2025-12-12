# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Preprocessing functions for EEG signal processing.

This module provides filtering, downsampling, and baseline correction
operations for P300 epoch data.

Author: Dakksh Gupta
Date: 2025-12-12
"""
This file is part of P300BCI-Speller-Cursor.
Copyright (c) 2025 Dakksh Gupta.
Licensed under the Apache License, Version 2.0. See LICENSE.

import logging
from typing import Tuple, Optional
import numpy as np
from scipy import signal
from scipy.signal import butter, filtfilt, resample

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def bandpass_filter(
    data: np.ndarray,
    sfreq: float,
    l_freq: float = 0.1,
    h_freq: float = 10.0,
    order: int = 4
) -> np.ndarray:
    """
    Apply bandpass filter to EEG data.
    
    Uses a Butterworth filter with zero-phase filtering (filtfilt).
    
    Parameters
    ----------
    data : np.ndarray
        EEG data, shape (n_channels, n_samples) or (n_samples,)
    sfreq : float
        Sampling frequency in Hz
    l_freq : float
        Lower cutoff frequency in Hz (default: 0.1)
    h_freq : float
        Upper cutoff frequency in Hz (default: 10.0)
    order : int
        Filter order (default: 4)
        
    Returns
    -------
    np.ndarray
        Filtered data with same shape as input
        
    Notes
    -----
    Default 0.1-10 Hz captures P300 frequency range.
    Higher frequencies (>10 Hz) contain artifacts and noise.
    """
    nyquist = sfreq / 2.0
    
    if l_freq <= 0:
        raise ValueError(f"l_freq must be > 0, got {l_freq}")
    if h_freq >= nyquist:
        raise ValueError(f"h_freq must be < Nyquist ({nyquist} Hz), got {h_freq}")
    
    # Normalize frequencies
    low = l_freq / nyquist
    high = h_freq / nyquist
    
    # Design Butterworth filter
    b, a = butter(order, [low, high], btype='band')
    
    # Apply zero-phase filter
    if data.ndim == 1:
        filtered = filtfilt(b, a, data)
    else:
        # Apply to each channel
        filtered = np.zeros_like(data)
        for i in range(data.shape[0]):
            filtered[i, :] = filtfilt(b, a, data[i, :])
    
    return filtered


def notch_filter(
    data: np.ndarray,
    sfreq: float,
    freqs: list = [50],
    quality: float = 30.0
) -> np.ndarray:
    """
    Apply notch filter to remove line noise.
    
    Parameters
    ----------
    data : np.ndarray
        EEG data, shape (n_channels, n_samples) or (n_samples,)
    sfreq : float
        Sampling frequency in Hz
    freqs : list
        Frequencies to notch out (Hz), default [50] for EU power line
        Use [60] for US power line
    quality : float
        Quality factor (default: 30.0)
        
    Returns
    -------
    np.ndarray
        Notch-filtered data
    """
    filtered = data.copy()
    
    for freq in freqs:
        # Design notch filter
        b, a = signal.iirnotch(freq, quality, sfreq)
        
        # Apply filter
        if filtered.ndim == 1:
            filtered = filtfilt(b, a, filtered)
        else:
            for i in range(filtered.shape[0]):
                filtered[i, :] = filtfilt(b, a, filtered[i, :])
    
    return filtered


def downsample(
    epoch: np.ndarray,
    orig_sfreq: float,
    target_sfreq: float = 128.0
) -> np.ndarray:
    """
    Downsample epoch to target sampling frequency.
    
    Uses scipy.signal.resample for high-quality resampling.
    
    Parameters
    ----------
    epoch : np.ndarray
        EEG epoch, shape (n_channels, n_samples) or (n_samples,)
    orig_sfreq : float
        Original sampling frequency in Hz
    target_sfreq : float
        Target sampling frequency in Hz (default: 128)
        
    Returns
    -------
    np.ndarray
        Downsampled epoch
        
    Notes
    -----
    Always filter before downsampling to avoid aliasing.
    Default target of 128 Hz is sufficient for P300 (< 10 Hz).
    """
    if orig_sfreq <= target_sfreq:
        logger.warning(f"orig_sfreq ({orig_sfreq}) <= target ({target_sfreq}), no downsampling")
        return epoch
    
    # Calculate new number of samples
    if epoch.ndim == 1:
        n_samples = epoch.shape[0]
    else:
        n_samples = epoch.shape[1]
    
    new_n_samples = int(n_samples * target_sfreq / orig_sfreq)
    
    # Resample
    if epoch.ndim == 1:
        downsampled = resample(epoch, new_n_samples)
    else:
        downsampled = np.zeros((epoch.shape[0], new_n_samples))
        for i in range(epoch.shape[0]):
            downsampled[i, :] = resample(epoch[i, :], new_n_samples)
    
    return downsampled


def baseline_correction(
    epoch: np.ndarray,
    pre_tmin: float = -0.1,
    pre_tmax: float = 0.0,
    sfreq: float = 128.0,
    mode: str = 'mean'
) -> np.ndarray:
    """
    Apply baseline correction to epoch.
    
    Subtracts the mean (or median) of the pre-stimulus period from the epoch.
    
    Parameters
    ----------
    epoch : np.ndarray
        EEG epoch, shape (n_channels, n_samples) or (n_samples,)
    pre_tmin : float
        Start of baseline period in seconds (negative = before stimulus)
    pre_tmax : float
        End of baseline period in seconds (typically 0 = stimulus onset)
    sfreq : float
        Sampling frequency in Hz
    mode : str
        'mean' or 'median' baseline
        
    Returns
    -------
    np.ndarray
        Baseline-corrected epoch
        
    Notes
    -----
    Typical baseline: -0.1 to 0 seconds (100ms pre-stimulus)
    Removes slow drifts and DC offsets.
    """
    # Convert time to sample indices
    # Assuming epoch starts at time 0 (stimulus onset)
    # We need to shift indices if epoch includes pre-stimulus period
    
    # For simplicity, assume epoch starts at tmin (e.g., -0.2s)
    # and baseline is within the epoch
    
    # If epoch doesn't include baseline period, return as-is
    if pre_tmax <= 0:
        # Baseline is pre-stimulus, need to extract from beginning of epoch
        baseline_start = 0
        baseline_end = int(abs(pre_tmin - pre_tmax) * sfreq)
    else:
        logger.warning("Baseline period includes post-stimulus data")
        baseline_start = 0
        baseline_end = int(pre_tmax * sfreq)
    
    # Ensure indices are valid
    if epoch.ndim == 1:
        n_samples = epoch.shape[0]
    else:
        n_samples = epoch.shape[1]
    
    baseline_end = min(baseline_end, n_samples)
    
    if baseline_end <= baseline_start:
        logger.warning("Invalid baseline period, skipping correction")
        return epoch
    
    # Compute baseline
    if epoch.ndim == 1:
        baseline_window = epoch[baseline_start:baseline_end]
        if mode == 'mean':
            baseline_value = np.mean(baseline_window)
        else:
            baseline_value = np.median(baseline_window)
        corrected = epoch - baseline_value
    else:
        corrected = np.zeros_like(epoch)
        for i in range(epoch.shape[0]):
            baseline_window = epoch[i, baseline_start:baseline_end]
            if mode == 'mean':
                baseline_value = np.mean(baseline_window)
            else:
                baseline_value = np.median(baseline_window)
            corrected[i, :] = epoch[i, :] - baseline_value
    
    return corrected


def preprocess_epoch(
    epoch: np.ndarray,
    sfreq: float,
    l_freq: float = 0.1,
    h_freq: float = 10.0,
    target_sfreq: float = 128.0,
    apply_notch: bool = True,
    notch_freqs: list = [50],
    apply_baseline: bool = False
) -> Tuple[np.ndarray, float]:
    """
    Apply full preprocessing pipeline to single epoch.
    
    Pipeline:
    1. Bandpass filter
    2. Notch filter (optional)
    3. Downsample
    4. Baseline correction (optional)
    
    Parameters
    ----------
    epoch : np.ndarray
        Raw epoch, shape (n_channels, n_samples)
    sfreq : float
        Original sampling frequency
    l_freq : float
        Lower cutoff for bandpass (default: 0.1 Hz)
    h_freq : float
        Upper cutoff for bandpass (default: 10.0 Hz)
    target_sfreq : float
        Target sampling frequency after downsampling (default: 128 Hz)
    apply_notch : bool
        Whether to apply notch filter (default: True)
    notch_freqs : list
        Frequencies for notch filter (default: [50])
    apply_baseline : bool
        Whether to apply baseline correction (default: False)
        
    Returns
    -------
    tuple
        (preprocessed_epoch, new_sfreq)
    """
    # 1. Bandpass filter
    filtered = bandpass_filter(epoch, sfreq, l_freq, h_freq)
    
    # 2. Notch filter
    if apply_notch:
        filtered = notch_filter(filtered, sfreq, notch_freqs)
    
    # 3. Downsample
    if target_sfreq < sfreq:
        downsampled = downsample(filtered, sfreq, target_sfreq)
        new_sfreq = target_sfreq
    else:
        downsampled = filtered
        new_sfreq = sfreq
    
    # 4. Baseline correction (if enabled)
    if apply_baseline:
        corrected = baseline_correction(downsampled, sfreq=new_sfreq)
    else:
        corrected = downsampled
    
    return corrected, new_sfreq


def normalize_epochs(
    epochs: np.ndarray,
    method: str = 'zscore'
) -> np.ndarray:
    """
    Normalize epochs for classifier input.
    
    Parameters
    ----------
    epochs : np.ndarray
        Epochs array, shape (n_epochs, n_features) or (n_epochs, n_channels, n_times)
    method : str
        'zscore': standardize to mean=0, std=1
        'minmax': scale to [0, 1]
        
    Returns
    -------
    np.ndarray
        Normalized epochs
    """
    if method == 'zscore':
        mean = np.mean(epochs, axis=0, keepdims=True)
        std = np.std(epochs, axis=0, keepdims=True)
        std[std == 0] = 1.0  # Avoid division by zero
        normalized = (epochs - mean) / std
    elif method == 'minmax':
        min_val = np.min(epochs, axis=0, keepdims=True)
        max_val = np.max(epochs, axis=0, keepdims=True)
        range_val = max_val - min_val
        range_val[range_val == 0] = 1.0
        normalized = (epochs - min_val) / range_val
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return normalized


# Example usage
if __name__ == "__main__":
    # Create synthetic EEG signal
    sfreq = 256.0
    duration = 1.0
    n_channels = 8
    n_samples = int(sfreq * duration)
    
    # Generate signal: sine waves + noise
    t = np.linspace(0, duration, n_samples)
    signal_data = np.zeros((n_channels, n_samples))
    
    for ch in range(n_channels):
        # Low-frequency component (simulated P300)
        signal_data[ch, :] = np.sin(2 * np.pi * 5 * t)
        # High-frequency noise
        signal_data[ch, :] += 0.5 * np.sin(2 * np.pi * 50 * t)
        # Random noise
        signal_data[ch, :] += 0.2 * np.random.randn(n_samples)
    
    print(f"Original signal: shape={signal_data.shape}, sfreq={sfreq} Hz")
    
    # Preprocess
    preprocessed, new_sfreq = preprocess_epoch(
        signal_data,
        sfreq,
        l_freq=0.1,
        h_freq=10.0,
        target_sfreq=128.0,
        apply_notch=True,
        apply_baseline=False
    )
    
    print(f"Preprocessed: shape={preprocessed.shape}, sfreq={new_sfreq} Hz")
    print(f"Power reduction: {np.std(signal_data):.3f} -> {np.std(preprocessed):.3f}")

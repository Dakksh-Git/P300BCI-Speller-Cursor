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
Data loader for BNCI 008-2014 P300 speller dataset.

This file is part of P300BCI-Speller-Cursor.
Copyright (c) 2025 Dakksh Gupta.
Licensed under the Apache License, Version 2.0. See LICENSE.

This module provides functions to:
- Load raw EEG data from .mat files
- Extract stimulus events (flash onset, stimulus ID, target/non-target labels)
- Generate epoch iterators for downstream processing

Author: Dakksh Gupta
Date: 2025-12-12
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple, Iterator, Optional, Union
import numpy as np
import scipy.io as sio
import mne

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_wads2004_subject(
    subject: str,
    train: bool = True,
    data_path: str = "BCI_Comp_III/BCI_Comp_III_Wads_2004"
) -> Dict:
    """
    Load BCI Competition III Wads 2004 P300 speller data.
    
    This dataset provides explicit StimulusCode (1-12 for row/col flashes) and
    StimulusType (0=non-target, 1=target) fields.
    
    Parameters
    ----------
    subject : str
        Subject identifier ('A' or 'B')
    train : bool
        Load training (True) or test (False) data
    data_path : str
        Path to Wads_2004 dataset directory
        
    Returns
    -------
    dict
        Dictionary containing:
        - 'data': Raw EEG data (channels x samples)
        - 'sfreq': Sampling frequency in Hz
        - 'events': Event markers array (sample, 0, event_id)
        - 'ch_names': List of channel names
        - 'target_char': Target character per trial (if available)
        - 'stimulus_code': Stimulus codes per event (1-12)
        - 'stimulus_type': Target indicator per event (0 or 1)
        - 'labels': Per-sample labels if available
        - 'dataset_type': 'wads2004'
    """
    # Construct file path
    train_test = "Train" if train else "Test"
    filepath = Path(data_path) / f"Subject_{subject}_{train_test}.mat"
    
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset file not found: {filepath}")
    
    logger.info(f"Loading Wads2004 Subject {subject} ({train_test}) from {filepath}")
    
    # Load .mat file
    mat_data = sio.loadmat(str(filepath), struct_as_record=False, squeeze_me=True)
    
    # Wads2004 structure: Signal (trials x samples x channels), StimulusCode, StimulusType, Flashing
    if 'Signal' not in mat_data:
        raise ValueError("Expected 'Signal' field in Wads2004 .mat file")
    
    signal = mat_data['Signal']  # Shape: (n_trials, n_samples_per_trial, n_channels)
    n_trials, n_samples_per_trial, n_channels = signal.shape
    
    # Reshape to continuous: concatenate trials along time axis, transpose to (channels, samples)
    eeg_data = signal.reshape(n_trials * n_samples_per_trial, n_channels).T
    
    # Sampling frequency (Wads2004 uses 240 Hz)
    sfreq = 240.0
    
    # Channel names (64 channels for Wads2004)
    ch_names = [f"Ch{i+1}" for i in range(n_channels)]
    
    # Extract StimulusCode and StimulusType (same shape as Signal: trials x samples)
    stimulus_code_mat = mat_data.get('StimulusCode', None)
    stimulus_type_mat = mat_data.get('StimulusType', None)
    flashing_mat = mat_data.get('Flashing', None)
    
    # Flatten to match continuous EEG data
    if stimulus_code_mat is not None:
        stimulus_code_flat = stimulus_code_mat.reshape(-1)
    else:
        stimulus_code_flat = None
    
    if stimulus_type_mat is not None:
        stimulus_type_flat = stimulus_type_mat.reshape(-1)
    else:
        stimulus_type_flat = None
    
    if flashing_mat is not None:
        flashing_flat = flashing_mat.reshape(-1)
    else:
        flashing_flat = None
    
    # Extract events: transition from StimulusCode==0 to StimulusCode>0 marks stimulus onset
    events = []
    stimulus_codes = []
    stimulus_types = []
    
    if stimulus_code_flat is not None:
        # Find onsets: transition from 0 to non-zero
        code_shifted = np.concatenate([[0], stimulus_code_flat[:-1]])
        onsets = np.where((stimulus_code_flat > 0) & (code_shifted == 0))[0]
        
        for onset_idx in onsets:
            code = int(stimulus_code_flat[onset_idx])
            # Determine event_id: use code directly (1-12)
            # Optionally use stimulus_type to mark target vs non-target
            if stimulus_type_flat is not None:
                stim_type = int(stimulus_type_flat[onset_idx])
            else:
                stim_type = 0  # unknown
            
            # event_id convention: encode both code and target status
            # Simple: event_id = code (1-12); store target status separately
            event_id = code
            
            events.append([onset_idx, 0, event_id])
            stimulus_codes.append(code)
            stimulus_types.append(stim_type)
    
    if len(events) == 0:
        logger.warning("No events detected in Wads2004 data")
        events = [[0, 0, 1]]  # dummy
    
    events = np.array(events, dtype=int)
    
    # Target characters (if available in training data)
    target_chars = None
    if train and 'TargetChar' in mat_data:
        target_chars = mat_data['TargetChar']
    
    result = {
        'data': eeg_data,
        'sfreq': sfreq,
        'events': events,
        'ch_names': ch_names,
        'stimulus_code': stimulus_codes,
        'stimulus_type': stimulus_types,
        'target_char': target_chars,
        'labels': stimulus_type_flat,  # per-sample target indicator
        'dataset_type': 'wads2004',
        'n_trials': n_trials,
        'samples_per_trial': n_samples_per_trial,
    }
    
    logger.info(f"Loaded {n_channels} channels, {eeg_data.shape[1]} samples @ {sfreq} Hz")
    logger.info(f"Found {len(events)} events ({n_trials} trials)")
    
    return result


def load_bnci_subject(
    subject_id: int, 
    data_path: str = "BNCI_dataset"
) -> Dict:
    """
    Load BNCI 008-2014 subject data from .mat file.
    
    The BNCI 008-2014 dataset contains P300 speller data in MATLAB format.
    Each file contains EEG signals, sampling frequency, and stimulus information.
    
    Parameters
    ----------
    subject_id : int
        Subject ID (1-9 for A01-A09)
    data_path : str
        Path to directory containing dataset files
        
    Returns
    -------
    dict
        Dictionary containing:
        - 'data': Raw EEG data (channels x samples)
        - 'sfreq': Sampling frequency in Hz
        - 'events': Event markers array (sample, 0, event_id)
        - 'ch_names': List of channel names
        - 'target_char': Target character per trial (if available)
        - 'stimulus_code': Stimulus codes per event
        - 'stimulus_type': Row (1) or Column (2) indicator
        
    Notes
    -----
    TODO: Change data_path to your local BNCI dataset directory
    The .mat file structure may vary; adjust loading logic as needed.
    """
    # Construct file path
    filepath = Path(data_path) / f"A{subject_id:02d}.mat"
    
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {filepath}\n"
            f"Please download BNCI 008-2014 dataset from:\n"
            f"http://bnci-horizon-2020.eu/database/data-sets"
        )
    
    logger.info(f"Loading subject {subject_id} from {filepath}")
    
    # Load .mat file
    mat_data = sio.loadmat(str(filepath), struct_as_record=False, squeeze_me=True)
    
    # Extract data (structure may vary by dataset version)
    # Typical structure: mat_data['data'] contains the main structure
    if 'data' in mat_data:
        data_struct = mat_data['data']
        
        # Extract EEG signal (typically data_struct.X or data_struct.trial)
        if hasattr(data_struct, 'X'):
            eeg_data = data_struct.X.T  # Transpose to (channels, samples)
        elif hasattr(data_struct, 'trial'):
            # Handle cell array of trials
            trials = data_struct.trial
            if isinstance(trials, np.ndarray):
                eeg_data = np.concatenate([t for t in trials], axis=1)
            else:
                eeg_data = trials.T
        else:
            raise ValueError("Cannot find EEG data in .mat file structure")
        
        # Extract sampling frequency
        if hasattr(data_struct, 'fs'):
            sfreq = float(data_struct.fs)
        elif hasattr(data_struct, 'fsample'):
            sfreq = float(data_struct.fsample)
        else:
            logger.warning("Sampling frequency not found, using default 256 Hz")
            sfreq = 256.0
        
        # Extract channel names
        if hasattr(data_struct, 'label'):
            ch_names = list(data_struct.label)
        elif hasattr(data_struct, 'channels'):
            ch_names = list(data_struct.channels)
        else:
            # Default channel names for typical BCI setup
            n_channels = eeg_data.shape[0]
            ch_names = [f"Ch{i+1}" for i in range(n_channels)]
            logger.warning(f"Channel names not found, using default: {ch_names}")
        
        # Prepare containers
        events = []  # list of [sample, 0, event_id]
        stimulus_codes = []  # optional original stimulus code per event
        stimulus_types = []  # 0=row,1=col if known
        target_chars = []
        
        if hasattr(data_struct, 'y'):
            # y typically contains event labels (target=1, non-target=0)
            labels = np.array(data_struct.y)
        else:
            labels = None
        
        # Event derivation using per-sample labels (y) and trial markers when available.
        # Heuristic: A stimulus flash onset is detected when y transitions from 0 -> {1 or 2}.
        # event_id will be the label value (1=non-target, 2=target) to simplify downstream logic.
        if labels is not None:
            y_arr = labels.astype(int)
            # Determine search regions based on trial indices if present, else full range
            if hasattr(data_struct, 'trial'):
                trial_indices = np.array(data_struct.trial).astype(int)
                # Ensure sorted and within data bounds
                trial_indices = trial_indices[(trial_indices >= 0) & (trial_indices < eeg_data.shape[1])]
                trial_indices = np.unique(trial_indices)
                # Append end index for final trial segmentation
                seg_bounds = list(trial_indices) + [eeg_data.shape[1]]
                # Strategy: Group consecutive non-zero regions; take earliest onset in each group
                # that is separated by at least 200ms from previous group.
                min_sep_samples = int(0.20 * sfreq)  # 200ms minimum separation
                for t_i in range(len(seg_bounds) - 1):
                    start = seg_bounds[t_i]
                    end = seg_bounds[t_i + 1]
                    segment = y_arr[start:end]
                    if segment.size == 0:
                        continue
                    
                    # Find all transitions from 0->{1 or 2}
                    onset_candidates = np.where((segment > 0) & (np.concatenate([[0], segment[:-1]]) == 0))[0]
                    
                    # Group onsets that are within min_sep_samples of each other into single event
                    if len(onset_candidates) == 0:
                        continue
                    
                    groups = []
                    current_group = [onset_candidates[0]]
                    for i in range(1, len(onset_candidates)):
                        if onset_candidates[i] - onset_candidates[i-1] < min_sep_samples:
                            current_group.append(onset_candidates[i])
                        else:
                            groups.append(current_group)
                            current_group = [onset_candidates[i]]
                    groups.append(current_group)
                    
                    # Take first onset from each group; aggregate labels (prefer 2 over 1)
                    for group in groups:
                        first_rel = group[0]
                        sample_idx = start + first_rel
                        # Check if any position in group has label==2 (target); else use first label
                        labels_in_group = [int(y_arr[start + r]) for r in group[:10]]  # check first 10
                        label_val = 2 if 2 in labels_in_group else labels_in_group[0]
                        events.append([sample_idx, 0, label_val])
            else:
                # No trial markers; do global transition detection
                y_shift = np.concatenate([[0], y_arr[:-1]])
                onset_candidates = np.where((y_arr > 0) & (y_shift == 0))[0]
                min_sep_samples = int(0.20 * sfreq)
                
                if len(onset_candidates) == 0:
                    pass
                else:
                    # Group nearby onsets
                    groups = []
                    current_group = [onset_candidates[0]]
                    for i in range(1, len(onset_candidates)):
                        if onset_candidates[i] - onset_candidates[i-1] < min_sep_samples:
                            current_group.append(onset_candidates[i])
                        else:
                            groups.append(current_group)
                            current_group = [onset_candidates[i]]
                    groups.append(current_group)
                    
                    for group in groups:
                        sample_idx = group[0]
                        labels_in_group = [int(y_arr[idx]) for idx in group[:10]]
                        label_val = 2 if 2 in labels_in_group else labels_in_group[0]
                        events.append([sample_idx, 0, label_val])
        else:
            logger.warning("No per-sample labels 'y' found; falling back to synthetic events every 500ms")
            n_samples = eeg_data.shape[1]
            event_interval = int(0.5 * sfreq)
            event_samples = np.arange(0, n_samples, event_interval)
            events = [[s, 0, 1] for s in event_samples]

        if len(events) == 0:
            logger.warning("Event derivation produced zero events; creating minimal synthetic events")
            n_samples = eeg_data.shape[1]
            event_interval = int(0.5 * sfreq)
            event_samples = np.arange(0, n_samples, event_interval)
            events = [[s, 0, 1] for s in event_samples]
        
        events = np.array(events, dtype=int)
        
    else:
        raise ValueError("Unsupported .mat file structure")
    
    # Create result dictionary
    result = {
        'data': eeg_data,
        'sfreq': sfreq,
        'events': events,
        'ch_names': ch_names,
        'stimulus_code': stimulus_codes if stimulus_codes else None,
        'stimulus_type': stimulus_types if stimulus_types else None,
        'target_char': target_chars if target_chars else None,
        'labels': labels,
    }
    
    logger.info(f"Loaded {eeg_data.shape[0]} channels, {eeg_data.shape[1]} samples @ {sfreq} Hz")
    logger.info(f"Found {len(events)} events")
    
    return result


def load_subject(
    subject_id: Union[int, str],
    dataset: str = "auto",
    data_path: Optional[str] = None,
    **kwargs
) -> Dict:
    """
    Unified loader that auto-detects dataset type or uses explicit dataset parameter.
    
    Parameters
    ----------
    subject_id : int or str
        For BNCI: integer 1-9
        For Wads2004: string 'A' or 'B'
    dataset : str
        'auto' (detect from subject_id type), 'bnci', or 'wads2004'
    data_path : str, optional
        Override default data path
    **kwargs
        Additional arguments passed to specific loader (e.g., train=True for Wads2004)
        
    Returns
    -------
    dict
        Data dictionary from appropriate loader
    """
    if dataset == "auto":
        if isinstance(subject_id, int):
            dataset = "bnci"
        elif isinstance(subject_id, str):
            dataset = "wads2004"
        else:
            raise ValueError(f"Cannot auto-detect dataset from subject_id type: {type(subject_id)}")
    
    if dataset == "bnci":
        if data_path is None:
            data_path = "BNCI_dataset"
        return load_bnci_subject(subject_id, data_path=data_path)
    elif dataset == "wads2004":
        if data_path is None:
            data_path = "BCI_Comp_III/BCI_Comp_III_Wads_2004"
        train = kwargs.get('train', True)
        return load_wads2004_subject(subject_id, train=train, data_path=data_path)
    else:
        raise ValueError(f"Unknown dataset type: {dataset}")


def extract_stimulus_events(
    raw_dict: Dict
) -> List[Tuple[int, int, int, bool]]:
    """
    Extract stimulus events from raw data dictionary.
    
    Parameters
    ----------
    raw_dict : dict
        Dictionary returned by load_subject() or load_bnci_subject() or load_wads2004_subject()
        
    Returns
    -------
    list of tuples
        List of (onset_sample, stim_id, row_or_col, is_target) tuples where:
        - onset_sample: Sample index of stimulus onset
        - stim_id: Stimulus ID (0-11 for 6 rows + 6 columns, or 1-12 for Wads2004)
        - row_or_col: 0 for row, 1 for column (-1 if unknown)
        - is_target: True if this stimulus contains the target
        
    Notes
    -----
    For BNCI 008-2014 P300 speller (6x6 grid):
    - Rows: stim_id 0-5
    - Columns: stim_id 6-11
    
    For Wads2004 dataset:
    - StimulusCode 1-6: rows
    - StimulusCode 7-12: columns
    """
    events = raw_dict['events']
    stimulus_codes = raw_dict.get('stimulus_code', None)
    stimulus_types = raw_dict.get('stimulus_type', None)
    dataset_type = raw_dict.get('dataset_type', 'bnci')
    
    extracted_events = []
    
    labels = raw_dict.get('labels', None)

    for i, event in enumerate(events):
        onset_sample = event[0]
        event_id = event[2]
        
        # If stimulus_codes available (Wads2004), use explicit mapping
        if stimulus_codes is not None and i < len(stimulus_codes):
            code = stimulus_codes[i]
            # Wads2004: codes 1-12 map to row/col
            # Convention: 1-6 = rows 0-5, 7-12 = cols 0-5
            if 1 <= code <= 6:
                stim_id = code - 1  # row 0-5
                row_or_col = 0
            elif 7 <= code <= 12:
                stim_id = code - 7 + 6  # col 6-11
                row_or_col = 1
            else:
                stim_id = code
                row_or_col = -1
            
            # Target indicator from stimulus_type
            if stimulus_types is not None and i < len(stimulus_types):
                is_target = bool(stimulus_types[i])
            else:
                is_target = False
        else:
            # BNCI 008-2014: event_id from load == per-sample label at onset (1=non-target,2=target)
            # Assign stim_id sequential within file; row_or_col unknown -> set -1
            stim_id = i
            row_or_col = -1
            is_target = (event_id == 2)
        
        extracted_events.append((onset_sample, stim_id, row_or_col, is_target))
    
    n_targets = sum(1 for e in extracted_events if e[3])
    logger.info(f"Extracted {len(extracted_events)} stimulus events ({n_targets} targets)")
    
    return extracted_events


def generate_epoch_iterator(
    raw_dict: Dict,
    events: List[Tuple[int, int, int, bool]],
    tmin: float = 0.0,
    tmax: float = 0.8,
    picks: Union[str, List[str]] = 'all'
) -> Iterator[Tuple[np.ndarray, Dict]]:
    """
    Generate epochs around stimulus events.
    
    Parameters
    ----------
    raw_dict : dict
        Dictionary returned by load_bnci_subject()
    events : list
        List of event tuples from extract_stimulus_events()
    tmin : float
        Start time of epoch relative to stimulus (seconds)
    tmax : float
        End time of epoch relative to stimulus (seconds)
    picks : str or list
        Channels to include ('all' or list of channel names)
        
    Yields
    ------
    tuple
        (epoch_array, metadata) where:
        - epoch_array: (n_channels, n_timepoints) EEG segment
        - metadata: dict with 'stim_id', 'is_target', 'row_or_col', 'onset'
        
    Notes
    -----
    Epochs are not preprocessed (filtering, baseline correction done separately)
    """
    data = raw_dict['data']
    sfreq = raw_dict['sfreq']
    ch_names = raw_dict['ch_names']
    
    # Convert time to samples
    tmin_sample = int(tmin * sfreq)
    tmax_sample = int(tmax * sfreq)
    n_epoch_samples = tmax_sample - tmin_sample
    
    # Select channels
    if picks == 'all':
        channel_indices = list(range(data.shape[0]))
    else:
        channel_indices = [ch_names.index(ch) for ch in picks if ch in ch_names]
    
    logger.info(f"Generating epochs: {tmin}s to {tmax}s ({n_epoch_samples} samples)")
    logger.info(f"Using {len(channel_indices)} channels")
    
    for onset_sample, stim_id, row_or_col, is_target in events:
        # Extract epoch window
        start = onset_sample + tmin_sample
        end = onset_sample + tmax_sample
        
        # Check bounds
        if start < 0 or end > data.shape[1]:
            continue
        
        epoch = data[channel_indices, start:end]
        
        metadata = {
            'stim_id': stim_id,
            'is_target': is_target,
            'row_or_col': row_or_col,
            'onset': onset_sample,
            'tmin': tmin,
            'tmax': tmax,
            'sfreq': sfreq,
        }
        
        yield epoch, metadata


def create_mne_raw(raw_dict: Dict) -> mne.io.RawArray:
    """
    Convert raw_dict to MNE Raw object for advanced processing.
    
    Parameters
    ----------
    raw_dict : dict
        Dictionary returned by load_bnci_subject()
        
    Returns
    -------
    mne.io.RawArray
        MNE Raw object with EEG data
    """
    data = raw_dict['data']
    sfreq = raw_dict['sfreq']
    ch_names = raw_dict['ch_names']
    
    # Create MNE info
    info = mne.create_info(
        ch_names=ch_names,
        sfreq=sfreq,
        ch_types='eeg'
    )
    
    # Create Raw object
    raw = mne.io.RawArray(data, info, verbose=False)
    
    # Add events as annotations
    events = raw_dict['events']
    onset_times = events[:, 0] / sfreq
    durations = np.zeros(len(events))
    descriptions = [f"Stim_{e[2]}" for e in events]
    
    annotations = mne.Annotations(
        onset=onset_times,
        duration=durations,
        description=descriptions
    )
    raw.set_annotations(annotations)
    
    return raw


# Example usage
if __name__ == "__main__":
    # Load BNCI subject 1
    print("\n=== BNCI 008-2014 Example ===")
    raw_dict = load_subject(subject_id=1, dataset='bnci')
    
    # Extract events
    events = extract_stimulus_events(raw_dict)
    print(f"Total events: {len(events)}")
    print(f"Sample event: {events[0]}")
    
    # Generate epochs
    epoch_gen = generate_epoch_iterator(raw_dict, events, tmin=0.0, tmax=0.8)
    
    for i, (epoch, meta) in enumerate(epoch_gen):
        print(f"Epoch {i}: shape={epoch.shape}, target={meta['is_target']}")
        if i >= 5:
            break
    
    # Load Wads2004 subject A (train)
    print("\n=== Wads2004 Example ===")
    try:
        raw_dict_w = load_subject(subject_id='A', dataset='wads2004', train=True)
        events_w = extract_stimulus_events(raw_dict_w)
        print(f"Total events: {len(events_w)}")
        print(f"Sample events (first 5):")
        for i, e in enumerate(events_w[:5]):
            print(f"  Event {i}: onset={e[0]}, stim_id={e[1]}, row_or_col={e[2]}, is_target={e[3]}")
    except FileNotFoundError as e:
        print(f"Wads2004 dataset not found: {e}")

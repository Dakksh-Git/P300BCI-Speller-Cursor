#!/usr/bin/env python3
"""
Evaluate Wads2004 models on test data with per-sequence character selection.

For Wads2004 test data, targets are unknown (withheld for competition).
This script performs offline evaluation by:
1. Loading test data (Subject_A_Test.mat, Subject_B_Test.mat)
2. Grouping events by trial (sequence)
3. For each sequence, compute probabilities for all 12 row/col stimuli
4. Select character by intersecting max-prob row and max-prob column
5. Report per-sequence predictions (ground truth unavailable, so no accuracy)

Usage:
    python scripts/evaluate_wads2004_test.py --subjects A,B --model-pattern models/wads2004_subject{}_top12_lda_xdawn6.pkl
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import json
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_subject, extract_stimulus_events, generate_epoch_iterator
from src.preprocess import preprocess_epoch
from src.classifier import P300Classifier
from src.utils import ensure_dir


def convert_to_native(obj):
    """Recursively convert numpy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {convert_to_native(k): convert_to_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_native(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_to_native(item) for item in obj)
    else:
        return obj


def load_model_with_picks(model_path, cv_json_path):
    """Load model and channel picks from CV json."""
    clf = P300Classifier.load(model_path)
    
    # Load picks from CV json
    with open(cv_json_path, 'r') as f:
        cv_data = json.load(f)
    picks = cv_data.get('picks', None)
    
    return clf, picks


def group_events_by_trial(events, samples_per_trial):
    """Group events into trials based on onset sample index.
    
    Wads2004 test data: 100 trials × 7794 samples/trial.
    Each trial contains one sequence of 12 row/col flashes repeated ~15 times.
    """
    trial_events = defaultdict(list)
    for onset, stim_id, row_or_col, is_target in events:
        trial_idx = onset // samples_per_trial
        trial_events[trial_idx].append((onset, stim_id, row_or_col, is_target))
    return trial_events


def evaluate_subject_test(subject, model_path, cv_json_path, l_freq=0.1, h_freq=10.0, target_sfreq=128.0):
    """Evaluate on Wads2004 test data for one subject."""
    
    print(f"\n{'='*60}")
    print(f"Evaluating Subject {subject} on Test Data")
    print(f"{'='*60}")
    
    # Load model and picks
    clf, picks = load_model_with_picks(model_path, cv_json_path)
    print(f"Loaded model: {model_path}")
    print(f"Using {len(picks) if picks else 'all'} channels: {picks}")
    
    # Load test data (train=False)
    raw = load_subject(subject_id=subject, dataset='wads2004', train=False)
    events = extract_stimulus_events(raw)
    
    print(f"Test data: {raw['n_trials']} trials, {len(events)} events")
    print(f"Samples per trial: {raw['samples_per_trial']}")
    
    # Generate epochs with picks
    epoch_gen = generate_epoch_iterator(raw, events, tmin=-0.2, tmax=0.8, picks=picks)
    
    # Preprocess and collect all epochs, track original event indices
    X_list = []
    event_metadata = []
    valid_event_indices = []
    
    for event_idx, (epoch_data, meta) in enumerate(epoch_gen):
        ep_prep, _ = preprocess_epoch(
            epoch_data, raw['sfreq'],
            l_freq=l_freq, h_freq=h_freq, target_sfreq=target_sfreq,
            apply_notch=True, apply_baseline=False
        )
        X_list.append(ep_prep)
        event_metadata.append(meta)
        valid_event_indices.append(event_idx)
    
    X = np.stack(X_list, axis=0)
    print(f"Preprocessed epochs: X.shape = {X.shape}")
    
    # Predict probabilities
    probs_raw = clf.predict_proba(X)
    # Handle both 1D and 2D outputs
    if probs_raw.ndim == 2:
        probs = probs_raw[:, 1]  # P(target) for binary classifier
    else:
        probs = probs_raw  # Already 1D
    
    # Group by trial
    trial_events = group_events_by_trial(events, raw['samples_per_trial'])
    
    print(f"\nPer-sequence analysis:")
    print(f"{'Trial':<8} {'Row Pred':<10} {'Col Pred':<10} {'Row Prob':<12} {'Col Prob':<12}")
    print("-" * 60)
    
    sequence_predictions = []
    
    for trial_idx in sorted(trial_events.keys()):
        trial_event_list = trial_events[trial_idx]
        
        # Map event index to prob (only valid events that produced epochs)
        # Find indices in events list and check if they're in valid_event_indices
        event_indices = []
        for te in trial_event_list:
            # Find index in events list
            for i, e in enumerate(events):
                if e[0] == te[0]:  # match onset
                    # Check if this event produced a valid epoch
                    if i in valid_event_indices:
                        # Map to position in X/probs array
                        epoch_idx = valid_event_indices.index(i)
                        event_indices.append(epoch_idx)
                    break
        
        if len(event_indices) == 0:
            continue  # Skip trials with no valid epochs
        
        # Get probs for this trial
        trial_probs = probs[event_indices]
        
        # Separate row (stim_id 0-5) and col (stim_id 6-11)
        row_probs = defaultdict(list)
        col_probs = defaultdict(list)
        
        for epoch_idx in event_indices:
            # Get corresponding event from trial_event_list
            # Find which trial event this epoch corresponds to
            original_event_idx = valid_event_indices[epoch_idx]
            onset, stim_id, row_or_col, _ = events[original_event_idx]
            
            p = probs[epoch_idx]
            if row_or_col == 0:  # row
                row_probs[stim_id].append(p)
            elif row_or_col == 1:  # col
                col_probs[stim_id].append(p)
        
        # Aggregate: mean prob per stim_id
        row_means = {sid: float(np.mean(ps)) for sid, ps in row_probs.items()}
        col_means = {sid: float(np.mean(ps)) for sid, ps in col_probs.items()}
        
        # Select max
        if row_means:
            pred_row = int(max(row_means, key=row_means.get))
            pred_row_prob = row_means[pred_row]
        else:
            pred_row = -1
            pred_row_prob = 0.0
        
        if col_means:
            pred_col = int(max(col_means, key=col_means.get))
            pred_col_prob = col_means[pred_col]
        else:
            pred_col = -1
            pred_col_prob = 0.0
        
        # Map to character (6×6 grid): row 0-5, col 6-11 → col offset 0-5
        # Character index = row*6 + col_offset
        if pred_row >= 0 and pred_col >= 6:
            col_offset = pred_col - 6
            char_idx = pred_row * 6 + col_offset
        else:
            char_idx = -1
        
        sequence_predictions.append({
            'trial': trial_idx,
            'pred_row': int(pred_row),
            'pred_col': int(pred_col),
            'pred_row_prob': float(pred_row_prob),
            'pred_col_prob': float(pred_col_prob),
            'char_idx': int(char_idx)
        })
        
        print(f"{trial_idx:<8} {pred_row:<10} {pred_col:<10} {pred_row_prob:<12.4f} {pred_col_prob:<12.4f}")
    
    print(f"\nTotal sequences evaluated: {len(sequence_predictions)}")
    
    return {
        'subject': str(subject),
        'n_trials': int(len(sequence_predictions)),
        'predictions': sequence_predictions
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate Wads2004 models on test data')
    parser.add_argument('--subjects', type=str, default='A,B', help='Comma-separated subjects')
    parser.add_argument('--model-pattern', type=str, 
                       default='models/wads2004_subject{}_top12_lda_xdawn6.pkl',
                       help='Model path pattern (use {} for subject placeholder)')
    parser.add_argument('--cv-pattern', type=str,
                       default='models/wads2004_subject{}_top12_cv.json',
                       help='CV json path pattern (use {} for subject placeholder)')
    parser.add_argument('--output', type=str, default='models/wads2004_test_evaluation.json',
                       help='Output JSON path')
    args = parser.parse_args()
    
    subjects = [s.strip() for s in args.subjects.split(',') if s.strip()]
    
    all_results = []
    
    for subj in subjects:
        model_path = args.model_pattern.replace('{}', subj)
        cv_path = args.cv_pattern.replace('{}', subj)
        
        if not Path(model_path).exists():
            print(f"Model not found: {model_path}, skipping {subj}")
            continue
        if not Path(cv_path).exists():
            print(f"CV json not found: {cv_path}, skipping {subj}")
            continue
        
        result = evaluate_subject_test(subj, model_path, cv_path)
        all_results.append(result)
    
    # Save results
    if all_results:
        ensure_dir(Path(args.output).parent)
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(convert_to_native({'results': all_results}), f, indent=2)
        print(f"\n{'='*60}")
        print(f"Results saved to: {args.output}")
        print(f"{'='*60}")


if __name__ == '__main__':
    main()

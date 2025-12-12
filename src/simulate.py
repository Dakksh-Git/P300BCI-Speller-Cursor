"""
Offline simulation of P300-based cursor control.

This script simulates cursor movement using trained classifier on dataset.

This file is part of P300BCI-Speller-Cursor.
Copyright (c) 2025 Dakksh Gupta.
Licensed under the Apache License, Version 2.0. See LICENSE.

Author: Dakksh Gupta
Date: 2025-12-12
"""

import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .data_loader import load_bnci_subject, extract_stimulus_events, generate_epoch_iterator
from .preprocess import preprocess_epoch
from .classifier import P300Classifier
from .mapping import aggregate_scores_to_direction, move_cursor
from .utils import save_json, save_csv, plot_cursor_trajectory, ensure_dir

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def simulate_cursor_control(
    subject_id: int,
    model_path: str,
    data_path: str = "BNCI_dataset",
    n_trials: Optional[int] = None,
    output_dir: str = "results"
) -> Dict:
    """
    Simulate offline cursor control.
    
    Parameters
    ----------
    subject_id : int
        Subject ID (1-9)
    model_path : str
        Path to trained classifier model
    data_path : str
        Path to dataset directory
    n_trials : int, optional
        Number of trials to simulate (None = all)
    output_dir : str
        Output directory for results
        
    Returns
    -------
    dict
        Simulation results and metrics
    """
    logger.info(f"Starting simulation for subject {subject_id}")
    
    # Load trained classifier
    clf = P300Classifier.load(model_path)
    logger.info(f"Loaded classifier from {model_path}")
    
    # Load subject data
    raw_dict = load_bnci_subject(subject_id, data_path)
    events = extract_stimulus_events(raw_dict)
    
    logger.info(f"Loaded {len(events)} events")
    
    # Group events into sequences (trials)
    # Assuming each sequence has 12 flashes (6 rows + 6 cols)
    sequence_length = 12
    n_sequences = len(events) // sequence_length
    
    if n_trials is not None:
        n_sequences = min(n_sequences, n_trials)
    
    logger.info(f"Simulating {n_sequences} trials")
    
    # Initialize cursor
    cursor_pos = (400, 300)  # Center of 800x600 screen
    cursor_history = [cursor_pos]
    direction_history = []
    
    # Track results
    trial_results = []
    
    # Process each sequence
    for trial_idx in range(n_sequences):
        start_idx = trial_idx * sequence_length
        end_idx = start_idx + sequence_length
        
        if end_idx > len(events):
            break
        
        trial_events = events[start_idx:end_idx]
        
        # Generate epochs for this trial
        epochs = []
        stimulus_ids = []
        stimulus_types = []
        
        for onset, stim_id, row_or_col, is_target in trial_events:
            # Get epoch
            epoch_gen = generate_epoch_iterator(
                raw_dict,
                [(onset, stim_id, row_or_col, is_target)],
                tmin=0.0,
                tmax=0.8
            )
            
            try:
                epoch_data, meta = next(epoch_gen)
                
                # Preprocess
                epoch_prep, _ = preprocess_epoch(
                    epoch_data,
                    raw_dict['sfreq'],
                    l_freq=0.1,
                    h_freq=10.0,
                    target_sfreq=128.0
                )
                
                epochs.append(epoch_prep)
                stimulus_ids.append(stim_id)
                stimulus_types.append(row_or_col == 0)  # True for row
            except StopIteration:
                continue
        
        if len(epochs) == 0:
            continue
        
        # Stack epochs
        epochs_array = np.stack(epochs, axis=0)  # (n_stimuli, n_channels, n_times)
        
        # Classify each stimulus
        proba_scores = clf.predict_proba(epochs_array)
        
        # Build stimulus scores list
        stimulus_scores = []
        for stim_id, is_row, prob in zip(stimulus_ids, stimulus_types, proba_scores):
            stimulus_scores.append((stim_id, is_row, prob))
        
        # Aggregate to direction
        direction, direction_scores = aggregate_scores_to_direction(stimulus_scores)
        
        # Move cursor
        cursor_pos = move_cursor(cursor_pos, direction, step_size=50)
        
        # Store results
        cursor_history.append(cursor_pos)
        direction_history.append(direction)
        
        trial_results.append({
            'trial': trial_idx + 1,
            'direction': direction,
            'confidence': direction_scores[direction],
            'cursor_x': cursor_pos[0],
            'cursor_y': cursor_pos[1],
            'scores': direction_scores
        })
        
        if (trial_idx + 1) % 10 == 0:
            logger.info(f"  Completed trial {trial_idx + 1}/{n_sequences}")
    
    # Compute statistics
    direction_counts = pd.Series(direction_history).value_counts()
    
    results = {
        'subject_id': subject_id,
        'n_trials': len(trial_results),
        'direction_counts': direction_counts.to_dict(),
        'cursor_history': cursor_history,
        'direction_history': direction_history,
        'trial_results': trial_results
    }
    
    # Save results
    ensure_dir(output_dir)
    
    # Save trial-by-trial results as CSV
    df_results = pd.DataFrame(trial_results)
    csv_path = Path(output_dir) / f"subject{subject_id}_trials.csv"
    save_csv(df_results, str(csv_path))
    
    # Save summary as JSON
    summary = {
        'subject_id': subject_id,
        'n_trials': len(trial_results),
        'direction_counts': direction_counts.to_dict(),
        'final_position': cursor_pos
    }
    json_path = Path(output_dir) / f"subject{subject_id}_summary.json"
    save_json(summary, str(json_path))
    
    # Plot trajectory
    plot_path = Path(output_dir) / f"subject{subject_id}_trajectory.png"
    plot_cursor_trajectory(cursor_history, direction_history, save_path=str(plot_path))
    
    # Plot cumulative direction distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Direction histogram
    direction_counts.plot(kind='bar', ax=axes[0])
    axes[0].set_title('Direction Distribution')
    axes[0].set_xlabel('Direction')
    axes[0].set_ylabel('Count')
    axes[0].grid(True, alpha=0.3)
    
    # Confidence over time
    confidences = [t['confidence'] for t in trial_results]
    axes[1].plot(confidences, marker='o', linewidth=1.5)
    axes[1].set_title('Confidence Over Trials')
    axes[1].set_xlabel('Trial')
    axes[1].set_ylabel('Confidence')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    dist_path = Path(output_dir) / f"subject{subject_id}_distribution.png"
    plt.savefig(dist_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Simulation complete! Results saved to {output_dir}")
    logger.info(f"Direction distribution: {direction_counts.to_dict()}")
    logger.info(f"Final cursor position: {cursor_pos}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Simulate offline cursor control")
    parser.add_argument('--subject', type=int, required=True, help='Subject ID (1-9)')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--data-path', type=str, default='BNCI_dataset', help='Dataset directory')
    parser.add_argument('--n-trials', type=int, default=None, help='Number of trials to simulate')
    parser.add_argument('--output', type=str, default='results', help='Output directory')
    
    args = parser.parse_args()
    
    simulate_cursor_control(
        subject_id=args.subject,
        model_path=args.model,
        data_path=args.data_path,
        n_trials=args.n_trials,
        output_dir=args.output
    )


if __name__ == "__main__":
    main()

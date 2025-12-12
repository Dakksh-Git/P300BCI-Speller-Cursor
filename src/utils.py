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
Utility functions for P300BCI-Speller-Cursor system.

This module provides helper functions for I/O, metrics, and visualization.

This file is part of P300BCI-Speller-Cursor.
Copyright (c) 2025 Dakksh Gupta.
Licensed under the Apache License, Version 2.0. See LICENSE.

Author: Dakksh Gupta
Date: 2025-12-12
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def save_json(data: Dict, filepath: str):
    """Save dictionary to JSON file."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
    
    logger.info(f"Saved JSON to {filepath}")


def load_json(filepath: str) -> Dict:
    """Load dictionary from JSON file."""
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    logger.info(f"Loaded JSON from {filepath}")
    return data


def save_csv(data: pd.DataFrame, filepath: str):
    """Save DataFrame to CSV file."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    data.to_csv(filepath, index=False)
    logger.info(f"Saved CSV to {filepath}")


def load_csv(filepath: str) -> pd.DataFrame:
    """Load DataFrame from CSV file."""
    data = pd.read_csv(filepath)
    logger.info(f"Loaded CSV from {filepath}")
    return data


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Compute classification metrics.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    y_proba : np.ndarray, optional
        Predicted probabilities (for AUC)
        
    Returns
    -------
    dict
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='binary', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='binary', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='binary', zero_division=0),
    }
    
    if y_proba is not None:
        from sklearn.metrics import roc_auc_score
        try:
            metrics['auc'] = roc_auc_score(y_true, y_proba)
        except:
            metrics['auc'] = 0.0
    
    return metrics


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str] = ['Non-target', 'Target'],
    save_path: Optional[str] = None
):
    """
    Plot confusion matrix.
    
    Parameters
    ----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    labels : list
        Class labels for display
    save_path : str, optional
        Path to save figure
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=labels,
           yticklabels=labels,
           title='Confusion Matrix',
           ylabel='True label',
           xlabel='Predicted label')
    
    # Add text annotations
    fmt = 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                   ha="center", va="center",
                   color="white" if cm[i, j] > thresh else "black")
    
    fig.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved confusion matrix to {save_path}")
    
    plt.close()


def plot_erp_comparison(
    epochs_target: np.ndarray,
    epochs_nontarget: np.ndarray,
    channel_idx: int = 0,
    times: Optional[np.ndarray] = None,
    save_path: Optional[str] = None
):
    """
    Plot ERP comparison between target and non-target.
    
    Parameters
    ----------
    epochs_target : np.ndarray
        Target epochs, shape (n_epochs, n_channels, n_times)
    epochs_nontarget : np.ndarray
        Non-target epochs
    channel_idx : int
        Channel to plot
    times : np.ndarray, optional
        Time vector (seconds)
    save_path : str, optional
        Path to save figure
    """
    erp_target = np.mean(epochs_target[:, channel_idx, :], axis=0)
    erp_nontarget = np.mean(epochs_nontarget[:, channel_idx, :], axis=0)
    
    if times is None:
        times = np.arange(erp_target.shape[0]) / 128.0  # Assume 128 Hz
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    ax.plot(times, erp_target, label='Target', linewidth=2)
    ax.plot(times, erp_nontarget, label='Non-target', linewidth=2)
    ax.axhline(0, color='k', linestyle='--', alpha=0.3)
    ax.axvline(0.3, color='r', linestyle='--', alpha=0.3, label='~P300')
    
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude (μV)')
    ax.set_title(f'ERP Comparison - Channel {channel_idx}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved ERP plot to {save_path}")
    
    plt.close()


def plot_cursor_trajectory(
    positions: List[tuple],
    directions: List[str],
    canvas_size: tuple = (800, 600),
    save_path: Optional[str] = None
):
    """
    Plot cursor movement trajectory.
    
    Parameters
    ----------
    positions : list of tuples
        List of (x, y) positions
    directions : list
        List of direction commands
    canvas_size : tuple
        (width, height) of canvas
    save_path : str, optional
        Path to save figure
    """
    positions = np.array(positions)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot trajectory
    ax.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, alpha=0.6, label='Trajectory')
    ax.scatter(positions[:, 0], positions[:, 1], c=range(len(positions)), 
              cmap='viridis', s=50, zorder=3)
    
    # Mark start and end
    ax.scatter(positions[0, 0], positions[0, 1], c='green', s=200, marker='o', 
              label='Start', zorder=4)
    ax.scatter(positions[-1, 0], positions[-1, 1], c='red', s=200, marker='X', 
              label='End', zorder=4)
    
    # Add direction annotations (every 5 steps)
    for i in range(0, len(positions), 5):
        if i < len(directions):
            ax.annotate(directions[i], positions[i], fontsize=8, alpha=0.7)
    
    ax.set_xlim(0, canvas_size[0])
    ax.set_ylim(0, canvas_size[1])
    ax.set_xlabel('X Position (pixels)')
    ax.set_ylabel('Y Position (pixels)')
    ax.set_title('Cursor Trajectory')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()  # Invert Y to match screen coordinates
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved trajectory plot to {save_path}")
    
    plt.close()


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None
):
    """
    Plot training curves (accuracy, loss, etc.).
    
    Parameters
    ----------
    history : dict
        Dictionary with keys like 'train_acc', 'val_acc', etc.
    save_path : str, optional
        Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot accuracy
    if 'train_acc' in history:
        axes[0].plot(history['train_acc'], label='Train')
    if 'val_acc' in history:
        axes[0].plot(history['val_acc'], label='Validation')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Accuracy Over Epochs')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot loss
    if 'train_loss' in history:
        axes[1].plot(history['train_loss'], label='Train')
    if 'val_loss' in history:
        axes[1].plot(history['val_loss'], label='Validation')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].set_title('Loss Over Epochs')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved training curves to {save_path}")
    
    plt.close()


def ensure_dir(dirpath: str):
    """Create directory if it doesn't exist."""
    Path(dirpath).mkdir(parents=True, exist_ok=True)


def get_subject_path(subject_id: int, data_path: str = "BNCI_dataset") -> str:
    """Get path to subject data file."""
    return str(Path(data_path) / f"A{subject_id:02d}.mat")


def setup_logging(log_file: Optional[str] = None, level: int = logging.INFO):
    """
    Setup logging configuration.
    
    Parameters
    ----------
    log_file : str, optional
        Path to log file
    level : int
        Logging level (default: INFO)
    """
    handlers = [logging.StreamHandler()]
    
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=handlers
    )


# ============================================================================
# Enhanced P300 Aggregation and Decision Functions
# ============================================================================

def aggregate_probabilities_improved(
    probabilities: Dict[int, List[float]],
    method: str = 'mean',
    top_k: Optional[int] = None,
    normalize: bool = True
) -> Dict[int, float]:
    """
    Aggregate P300 probabilities per stimulus with improved methods.
    
    Parameters
    ----------
    probabilities : dict
        Dictionary mapping stimulus_id -> list of probabilities from multiple flashes
    method : str
        Aggregation method: 'mean', 'max', 'median', 'top_k_mean'
    top_k : int, optional
        For 'top_k_mean': average only the top-k highest probabilities
    normalize : bool
        Apply z-score normalization across all stimuli before aggregation
        
    Returns
    -------
    dict
        Dictionary mapping stimulus_id -> aggregated score
    """
    if not probabilities:
        return {}
    
    # Optional: z-score normalization across all probabilities
    if normalize:
        all_probs = np.concatenate([np.array(ps) for ps in probabilities.values()])
        mean_all = np.mean(all_probs)
        std_all = np.std(all_probs)
        
        if std_all > 1e-8:  # Avoid division by zero
            probabilities = {
                sid: [(p - mean_all) / std_all for p in ps]
                for sid, ps in probabilities.items()
            }
    
    aggregated = {}
    
    for stim_id, probs in probabilities.items():
        probs_array = np.array(probs)
        
        if method == 'mean':
            aggregated[stim_id] = float(np.mean(probs_array))
        
        elif method == 'max':
            aggregated[stim_id] = float(np.max(probs_array))
        
        elif method == 'median':
            aggregated[stim_id] = float(np.median(probs_array))
        
        elif method == 'top_k_mean':
            k = top_k if top_k is not None else max(1, len(probs) // 2)
            k = min(k, len(probs))
            top_probs = np.sort(probs_array)[-k:]
            aggregated[stim_id] = float(np.mean(top_probs))
        
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
    
    return aggregated


def select_direction_with_confidence(
    row_scores: Dict[int, float],
    col_scores: Dict[int, float],
    method: str = 'max_difference',
    threshold: float = 0.0
) -> tuple:
    """
    Select row/column prediction with confidence metric.
    
    Parameters
    ----------
    row_scores : dict
        Aggregated scores for row stimuli (stim_id 0-5)
    col_scores : dict
        Aggregated scores for col stimuli (stim_id 6-11)
    method : str
        Confidence calculation method:
        - 'max_difference': difference between max and 2nd-max
        - 'max_ratio': ratio of max to mean of others
        - 'max_score': just the max score itself
    threshold : float
        Minimum confidence required (default 0.0 = no threshold)
        
    Returns
    -------
    tuple
        (pred_row, pred_col, row_confidence, col_confidence, meets_threshold)
    """
    if not row_scores or not col_scores:
        return -1, -1, 0.0, 0.0, False
    
    # Find max for rows
    max_row = max(row_scores, key=row_scores.get)
    max_row_score = row_scores[max_row]
    
    # Find max for cols
    max_col = max(col_scores, key=col_scores.get)
    max_col_score = col_scores[max_col]
    
    # Calculate confidence
    if method == 'max_difference':
        # Difference between max and second-max
        row_sorted = sorted(row_scores.values(), reverse=True)
        col_sorted = sorted(col_scores.values(), reverse=True)
        
        row_conf = row_sorted[0] - row_sorted[1] if len(row_sorted) > 1 else row_sorted[0]
        col_conf = col_sorted[0] - col_sorted[1] if len(col_sorted) > 1 else col_sorted[0]
    
    elif method == 'max_ratio':
        # Ratio of max to mean of others
        other_rows = [s for sid, s in row_scores.items() if sid != max_row]
        other_cols = [s for sid, s in col_scores.items() if sid != max_col]
        
        row_conf = max_row_score / (np.mean(other_rows) + 1e-8) if other_rows else max_row_score
        col_conf = max_col_score / (np.mean(other_cols) + 1e-8) if other_cols else max_col_score
    
    elif method == 'max_score':
        # Just use the max score as confidence
        row_conf = max_row_score
        col_conf = max_col_score
    
    else:
        raise ValueError(f"Unknown confidence method: {method}")
    
    # Check if both meet threshold
    meets_threshold = (row_conf >= threshold) and (col_conf >= threshold)
    
    return max_row, max_col, float(row_conf), float(col_conf), meets_threshold


def apply_confirmation_logic(
    current_prediction: tuple,
    previous_predictions: List[tuple],
    required_confirmations: int = 2
) -> tuple:
    """
    Apply multi-cycle confirmation logic to reduce false positives.
    
    Parameters
    ----------
    current_prediction : tuple
        (row, col, row_conf, col_conf, meets_threshold) from current cycle
    previous_predictions : list
        List of previous prediction tuples
    required_confirmations : int
        Number of consecutive matching predictions required (default 2)
        
    Returns
    -------
    tuple
        (confirmed_row, confirmed_col, is_confirmed)
        Returns (-1, -1, False) if not confirmed
    """
    if required_confirmations <= 1:
        # No confirmation needed, just check threshold
        row, col, row_conf, col_conf, meets_threshold = current_prediction
        return (row, col, meets_threshold) if meets_threshold else (-1, -1, False)
    
    # Check if we have enough previous predictions
    if len(previous_predictions) < required_confirmations - 1:
        return -1, -1, False
    
    # Get the last N-1 predictions
    recent = previous_predictions[-(required_confirmations - 1):]
    
    # Extract row/col from current and recent
    current_row, current_col = current_prediction[0], current_prediction[1]
    current_meets_threshold = current_prediction[4]
    
    if not current_meets_threshold:
        return -1, -1, False
    
    # Check if all recent predictions match current
    for prev in recent:
        prev_row, prev_col = prev[0], prev[1]
        prev_meets_threshold = prev[4]
        
        if not prev_meets_threshold or prev_row != current_row or prev_col != current_col:
            return -1, -1, False
    
    # All confirmations match!
    return current_row, current_col, True


# Example usage
if __name__ == "__main__":
    # Example metrics
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 1, 0, 0, 0, 1])
    y_proba = np.array([0.1, 0.6, 0.8, 0.9, 0.2, 0.4, 0.3, 0.7])
    
    metrics = compute_metrics(y_true, y_pred, y_proba)
    print("Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.3f}")
    
    # Save metrics
    save_json(metrics, "test_metrics.json")
    
    # Plot confusion matrix
    plot_confusion_matrix(y_true, y_pred, save_path="test_confusion.png")
    
    # Example cursor trajectory
    positions = [(400, 300), (400, 250), (450, 250), (450, 300), (400, 300)]
    directions = ['UP', 'RIGHT', 'DOWN', 'LEFT']
    plot_cursor_trajectory(positions, directions, save_path="test_trajectory.png")
    
    print("\nTest plots generated successfully!")

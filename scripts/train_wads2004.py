#!/usr/bin/env python3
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
Train P300 classifier on BCI Competition III Wads 2004 dataset.

Usage:
    python scripts/train_wads2004.py --subject A --output models/wads2004_subjectA.pkl
    python scripts/train_wads2004.py --subject B --quick

Author: Dakksh Gupta
"""

import argparse
import logging
import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_subject, extract_stimulus_events, generate_epoch_iterator
from src.preprocess import preprocess_epoch
from src.classifier import P300Classifier, cross_validate_subject
from src.utils import save_json, ensure_dir

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_wads2004_classifier(
    subject: str,
    output_path: str = None,
    classifier_type: str = 'lda',
    n_components: int = 4,
    l_freq: float = 0.1,
    h_freq: float = 10.0,
    target_sfreq: float = 128.0,
    cv_folds: int = 5,
    quick_mode: bool = False,
    random_state: int = 42
):
    """
    Train P300 classifier on Wads2004 dataset.
    
    Parameters
    ----------
    subject : str
        Subject ID ('A' or 'B')
    output_path : str
        Path to save trained model
    classifier_type : str
        'lda' or 'logistic'
    n_components : int
        Number of xDAWN components
    l_freq : float
        Lower cutoff frequency (Hz)
    h_freq : float
        Upper cutoff frequency (Hz)
    target_sfreq : float
        Target sampling frequency (Hz)
    cv_folds : int
        Number of cross-validation folds
    quick_mode : bool
        If True, train on subset of data for testing
    random_state : int
        Random seed
    """
    logger.info(f"Training Wads2004 classifier for Subject {subject}")
    logger.info(f"  Classifier: {classifier_type}")
    logger.info(f"  xDAWN components: {n_components}")
    logger.info(f"  Bandpass: {l_freq}-{h_freq} Hz")
    logger.info(f"  Target sfreq: {target_sfreq} Hz")
    
    # Load training data
    logger.info("Loading Wads2004 training data...")
    raw_dict = load_subject(
        subject_id=subject,
        dataset='wads2004',
        train=True
    )
    
    events = extract_stimulus_events(raw_dict)
    logger.info(f"Loaded {len(events)} events from {raw_dict['n_trials']} trials")
    
    # Quick mode: use subset
    if quick_mode:
        logger.info("Quick mode: using first 1000 events")
        events = events[:1000]
    
    # Generate and preprocess epochs
    logger.info("Generating and preprocessing epochs...")
    epochs_list = []
    labels_list = []
    
    epoch_gen = generate_epoch_iterator(
        raw_dict,
        events,
        tmin=-0.2,
        tmax=0.8
    )
    
    for epoch_data, meta in tqdm(epoch_gen, total=len(events), desc="Processing epochs"):
        # Preprocess
        epoch_prep, _ = preprocess_epoch(
            epoch_data,
            raw_dict['sfreq'],
            l_freq=l_freq,
            h_freq=h_freq,
            target_sfreq=target_sfreq,
            apply_notch=True,
            apply_baseline=False
        )
        
        epochs_list.append(epoch_prep)
        labels_list.append(1 if meta['is_target'] else 0)
    
    # Stack epochs
    X = np.stack(epochs_list, axis=0)  # (n_epochs, n_channels, n_times)
    y = np.array(labels_list)
    
    logger.info(f"Dataset: X={X.shape}, y={y.shape}")
    logger.info(f"Target ratio: {np.mean(y):.3f}")
    logger.info(f"Class balance: {np.bincount(y)}")
    
    # Cross-validation
    if cv_folds > 1:
        logger.info(f"Running {cv_folds}-fold cross-validation...")
        cv_results = cross_validate_subject(
            X, y,
            classifier_type=classifier_type,
            n_components=n_components,
            cv_folds=cv_folds,
            random_state=random_state
        )
        
        logger.info(f"CV Accuracy: {cv_results['accuracy']:.3f} (+/- {cv_results['accuracy_std']:.3f})")
        logger.info(f"CV AUC: {cv_results['auc']:.3f} (+/- {cv_results['auc_std']:.3f})")
        
        # Optional metrics if available
        if 'precision' in cv_results:
            logger.info(f"CV Precision: {cv_results['precision']:.3f} (+/- {cv_results['precision_std']:.3f})")
        if 'recall' in cv_results:
            logger.info(f"CV Recall: {cv_results['recall']:.3f} (+/- {cv_results['recall_std']:.3f})")
        if 'f1' in cv_results:
            logger.info(f"CV F1: {cv_results['f1']:.3f} (+/- {cv_results['f1_std']:.3f})")
        
        # Save CV results
        if output_path:
            output_dir = Path(output_path).parent
            ensure_dir(output_dir)
            
            cv_path = output_dir / f"wads2004_subject{subject}_cv_results.json"
            results_dict = {
                'subject': subject,
                'dataset': 'wads2004',
                'n_trials': raw_dict['n_trials'],
                'n_events': len(events),
                'n_targets': int(np.sum(y)),
                'target_ratio': float(np.mean(y)),
                'classifier_type': classifier_type,
                'n_components': n_components,
                'l_freq': l_freq,
                'h_freq': h_freq,
                'target_sfreq': target_sfreq,
                'cv_folds': cv_folds,
                'accuracy': cv_results['accuracy'],
                'accuracy_std': cv_results['accuracy_std'],
                'auc': cv_results['auc'],
                'auc_std': cv_results['auc_std'],
                'confusion_matrix': cv_results['confusion_matrix'].tolist(),
            }
            
            # Add optional metrics if available
            for metric in ['precision', 'recall', 'f1']:
                if metric in cv_results:
                    results_dict[metric] = cv_results[metric]
                    results_dict[f'{metric}_std'] = cv_results[f'{metric}_std']
            
            save_json(results_dict, str(cv_path))
            logger.info(f"CV results saved to {cv_path}")
    
    # Train final model on all data
    logger.info("Training final model on all data...")
    clf = P300Classifier(
        classifier_type=classifier_type,
        n_components=n_components,
        use_xdawn=True,
        random_state=random_state
    )
    
    clf.fit(X, y, cv_folds=0, verbose=True)
    
    # Save model
    if output_path:
        ensure_dir(Path(output_path).parent)
        clf.save(output_path)
        logger.info(f"Model saved to {output_path}")
    
    logger.info("Training complete!")
    
    return clf


def main():
    parser = argparse.ArgumentParser(description="Train P300 classifier on Wads2004")
    parser.add_argument('--subject', type=str, required=True, choices=['A', 'B'], 
                       help='Subject ID (A or B)')
    parser.add_argument('--output', type=str, default=None, 
                       help='Output model path')
    parser.add_argument('--classifier', type=str, default='lda', choices=['lda', 'logistic'], 
                       help='Classifier type')
    parser.add_argument('--n-components', type=int, default=4, 
                       help='Number of xDAWN components')
    parser.add_argument('--l-freq', type=float, default=0.1, 
                       help='Lower cutoff frequency (Hz)')
    parser.add_argument('--h-freq', type=float, default=10.0, 
                       help='Upper cutoff frequency (Hz)')
    parser.add_argument('--sfreq', type=float, default=128.0, 
                       help='Target sampling frequency (Hz)')
    parser.add_argument('--cv-folds', type=int, default=5, 
                       help='Number of CV folds')
    parser.add_argument('--quick', action='store_true', 
                       help='Quick mode (subset of data)')
    parser.add_argument('--seed', type=int, default=42, 
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Default output path
    if args.output is None:
        args.output = f"models/wads2004_subject{args.subject}.pkl"
    
    train_wads2004_classifier(
        subject=args.subject,
        output_path=args.output,
        classifier_type=args.classifier,
        n_components=args.n_components,
        l_freq=args.l_freq,
        h_freq=args.h_freq,
        target_sfreq=args.sfreq,
        cv_folds=args.cv_folds,
        quick_mode=args.quick,
        random_state=args.seed
    )


if __name__ == "__main__":
    main()

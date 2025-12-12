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
Training script for P300 classifier.

Usage:
    python -m src.train --subject 1 --output models/subject1.pkl

This file is part of P300BCI-Speller-Cursor.
Copyright (c) 2025 Dakksh Gupta.
Licensed under the Apache License, Version 2.0. See LICENSE.

Author: Dakksh Gupta
Date: 2025-12-12
"""

import argparse
import logging
from pathlib import Path
import numpy as np
from tqdm import tqdm

from .data_loader import load_bnci_subject, extract_stimulus_events, generate_epoch_iterator
from .preprocess import preprocess_epoch
from .classifier import P300Classifier, cross_validate_subject
from .utils import save_json, plot_confusion_matrix, ensure_dir, setup_logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def train_subject_classifier(
    subject_id: int,
    data_path: str = "BNCI_dataset",
    output_path: str = None,
    classifier_type: str = 'lda',
    n_components: int = 2,
    l_freq: float = 0.1,
    h_freq: float = 10.0,
    target_sfreq: float = 128.0,
    cv_folds: int = 5,
    quick_mode: bool = False,
    random_state: int = 42
):
    """
    Train P300 classifier for a subject.
    
    Parameters
    ----------
    subject_id : int
        Subject ID (1-9)
    data_path : str
        Path to dataset directory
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
    logger.info(f"Training classifier for subject {subject_id}")
    logger.info(f"  Classifier: {classifier_type}")
    logger.info(f"  xDAWN components: {n_components}")
    logger.info(f"  Bandpass: {l_freq}-{h_freq} Hz")
    logger.info(f"  Target sfreq: {target_sfreq} Hz")
    
    # Load subject data
    logger.info("Loading data...")
    raw_dict = load_bnci_subject(subject_id, data_path)
    events = extract_stimulus_events(raw_dict)
    
    logger.info(f"Loaded {len(events)} events")
    
    # Quick mode: use subset
    if quick_mode:
        logger.info("Quick mode: using first 500 events")
        events = events[:500]
    
    # Generate and preprocess epochs
    logger.info("Generating and preprocessing epochs...")
    epochs_list = []
    labels_list = []
    
    epoch_gen = generate_epoch_iterator(
        raw_dict,
        events,
        tmin=0.0,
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
        
        # Save CV results
        if output_path:
            output_dir = Path(output_path).parent
            ensure_dir(output_dir)
            
            cv_path = output_dir / f"subject{subject_id}_cv_results.json"
            save_json({
                'accuracy': cv_results['accuracy'],
                'accuracy_std': cv_results['accuracy_std'],
                'auc': cv_results['auc'],
                'auc_std': cv_results['auc_std'],
                'confusion_matrix': cv_results['confusion_matrix'].tolist(),
            }, str(cv_path))
    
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
    parser = argparse.ArgumentParser(description="Train P300 classifier")
    parser.add_argument('--subject', type=int, required=True, help='Subject ID (1-9)')
    parser.add_argument('--data-path', type=str, default='BNCI_dataset', help='Dataset directory')
    parser.add_argument('--output', type=str, default=None, help='Output model path')
    parser.add_argument('--classifier', type=str, default='lda', choices=['lda', 'logistic'], 
                       help='Classifier type')
    parser.add_argument('--n-components', type=int, default=2, help='Number of xDAWN components')
    parser.add_argument('--l-freq', type=float, default=0.1, help='Lower cutoff frequency (Hz)')
    parser.add_argument('--h-freq', type=float, default=10.0, help='Upper cutoff frequency (Hz)')
    parser.add_argument('--sfreq', type=float, default=128.0, help='Target sampling frequency (Hz)')
    parser.add_argument('--cv-folds', type=int, default=5, help='Number of CV folds')
    parser.add_argument('--quick', action='store_true', help='Quick mode (subset of data)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Default output path
    if args.output is None:
        args.output = f"models/subject{args.subject}.pkl"
    
    train_subject_classifier(
        subject_id=args.subject,
        data_path=args.data_path,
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

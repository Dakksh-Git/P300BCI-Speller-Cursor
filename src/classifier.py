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
P300 classifier for binary target/non-target classification.

This module provides the P300Classifier class with training, evaluation,
and prediction functionality using LDA or Logistic Regression.

This file is part of P300BCI-Speller-Cursor.
Copyright (c) 2025 Dakksh Gupta.
Licensed under the Apache License, Version 2.0. See LICENSE.

Author: Dakksh Gupta
Date: 2025-12-12
"""

import logging
from pathlib import Path
from typing import Dict, Tuple, Optional, Any
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline
import joblib

from .features import XDAWNTransformer, epochs_to_feature_vector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class P300Classifier:
    """
    Binary classifier for P300 detection.
    
    Supports LDA and Logistic Regression with optional xDAWN spatial filtering.
    
    Parameters
    ----------
    classifier_type : str
        'lda' or 'logistic' (default: 'lda')
    n_components : int
        Number of xDAWN spatial components (default: 2)
    use_xdawn : bool
        Whether to use xDAWN spatial filtering (default: True)
    random_state : int
        Random seed for reproducibility (default: 42)
        
    Attributes
    ----------
    model : sklearn Pipeline
        Fitted classification pipeline
    xdawn : XDAWNTransformer
        Fitted xDAWN transformer (if use_xdawn=True)
    scaler : StandardScaler
        Fitted feature scaler
    """
    
    def __init__(
        self,
        classifier_type: str = 'lda',
        n_components: int = 2,
        use_xdawn: bool = True,
        random_state: int = 42
    ):
        self.classifier_type = classifier_type
        self.n_components = n_components
        self.use_xdawn = use_xdawn
        self.random_state = random_state
        
        self.model = None
        self.xdawn = None
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def _create_classifier(self):
        """Create the base classifier."""
        if self.classifier_type == 'lda':
            return LinearDiscriminantAnalysis(
                solver='lsqr',
                shrinkage='auto'
            )
        elif self.classifier_type == 'logistic':
            return LogisticRegression(
                solver='liblinear',
                random_state=self.random_state,
                max_iter=1000,
                class_weight='balanced'
            )
        else:
            raise ValueError(f"Unknown classifier type: {self.classifier_type}")
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv_folds: int = 5,
        verbose: bool = True
    ) -> 'P300Classifier':
        """
        Train the P300 classifier.
        
        Parameters
        ----------
        X : np.ndarray
            EEG epochs, shape (n_epochs, n_channels, n_times)
        y : np.ndarray
            Binary labels (1=target, 0=non-target), shape (n_epochs,)
        cv_folds : int
            Number of cross-validation folds for evaluation (default: 5)
        verbose : bool
            Print training progress (default: True)
            
        Returns
        -------
        self
        """
        n_epochs, n_channels, n_times = X.shape
        
        if verbose:
            logger.info(f"Training P300 classifier on {n_epochs} epochs")
            logger.info(f"Data shape: {X.shape}")
            logger.info(f"Target ratio: {np.mean(y):.3f}")
        
        # Step 1: Fit xDAWN spatial filter (if enabled)
        if self.use_xdawn:
            self.xdawn = XDAWNTransformer(n_components=self.n_components)
            self.xdawn.fit(X, y)
            
            # Transform epochs
            X_transformed = self.xdawn.transform(X)
            if verbose:
                logger.info(f"xDAWN transform: {X.shape} -> {X_transformed.shape}")
        else:
            X_transformed = X
            self.xdawn = None
        
        # Step 2: Extract features
        features = X_transformed.reshape(n_epochs, -1)
        
        if verbose:
            logger.info(f"Feature vectors: {features.shape}")
        
        # Step 3: Scale features
        features_scaled = self.scaler.fit_transform(features)
        
        # Step 4: Train classifier
        clf = self._create_classifier()
        clf.fit(features_scaled, y)
        
        # Create pipeline for inference
        self.model = clf
        self.is_fitted = True
        
        # Step 5: Cross-validation evaluation
        if cv_folds > 1:
            cv_scores = cross_val_score(
                clf,
                features_scaled,
                y,
                cv=cv_folds,
                scoring='roc_auc'
            )
            
            if verbose:
                logger.info(f"Cross-validation AUC: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
        
        # Final training score
        y_pred_proba = clf.predict_proba(features_scaled)[:, 1]
        train_auc = roc_auc_score(y, y_pred_proba)
        
        if verbose:
            logger.info(f"Training AUC: {train_auc:.3f}")
        
        return self
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict P300 probabilities for epochs.
        
        Parameters
        ----------
        X : np.ndarray
            EEG epochs, shape (n_epochs, n_channels, n_times)
            
        Returns
        -------
        np.ndarray
            P(target) probabilities, shape (n_epochs,)
        """
        if not self.is_fitted:
            raise ValueError("Classifier not fitted. Call fit() first.")
        
        n_epochs = X.shape[0]
        
        # Apply xDAWN if fitted
        if self.xdawn is not None:
            X_transformed = self.xdawn.transform(X)
        else:
            X_transformed = X
        
        # Extract features
        features = X_transformed.reshape(n_epochs, -1)
        
        # Scale features
        features_scaled = self.scaler.transform(features)
        
        # Predict probabilities
        proba = self.model.predict_proba(features_scaled)[:, 1]
        
        return proba
    
    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary labels for epochs.
        
        Parameters
        ----------
        X : np.ndarray
            EEG epochs, shape (n_epochs, n_channels, n_times)
        threshold : float
            Classification threshold (default: 0.5)
            
        Returns
        -------
        np.ndarray
            Binary predictions (1=target, 0=non-target), shape (n_epochs,)
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)
    
    def save(self, filepath: str):
        """
        Save trained classifier to disk.
        
        Parameters
        ----------
        filepath : str
            Path to save file (.pkl or .joblib)
        """
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted classifier")
        
        save_dict = {
            'model': self.model,
            'xdawn': self.xdawn,
            'scaler': self.scaler,
            'classifier_type': self.classifier_type,
            'n_components': self.n_components,
            'use_xdawn': self.use_xdawn,
            'random_state': self.random_state,
        }
        
        joblib.dump(save_dict, filepath)
        logger.info(f"Classifier saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'P300Classifier':
        """
        Load trained classifier from disk.
        
        Parameters
        ----------
        filepath : str
            Path to saved file
            
        Returns
        -------
        P300Classifier
            Loaded classifier instance
        """
        save_dict = joblib.load(filepath)
        
        # Create new instance
        classifier = cls(
            classifier_type=save_dict['classifier_type'],
            n_components=save_dict['n_components'],
            use_xdawn=save_dict['use_xdawn'],
            random_state=save_dict['random_state']
        )
        
        # Restore fitted components
        classifier.model = save_dict['model']
        classifier.xdawn = save_dict['xdawn']
        classifier.scaler = save_dict['scaler']
        classifier.is_fitted = True
        
        logger.info(f"Classifier loaded from {filepath}")
        
        return classifier


def cross_validate_subject(
    X: np.ndarray,
    y: np.ndarray,
    classifier_type: str = 'lda',
    n_components: int = 2,
    cv_folds: int = 5,
    random_state: int = 42
) -> Dict[str, Any]:
    """
    Perform cross-validation evaluation for a subject.
    
    Parameters
    ----------
    X : np.ndarray
        EEG epochs, shape (n_epochs, n_channels, n_times)
    y : np.ndarray
        Binary labels
    classifier_type : str
        'lda' or 'logistic'
    n_components : int
        Number of xDAWN components
    cv_folds : int
        Number of cross-validation folds
    random_state : int
        Random seed
        
    Returns
    -------
    dict
        Dictionary containing:
        - 'accuracy': Mean accuracy
        - 'auc': Mean AUC
        - 'confusion_matrix': Confusion matrix
        - 'classification_report': Detailed metrics
        - 'fold_scores': Per-fold scores
    """
    logger.info(f"Cross-validating with {cv_folds} folds")
    
    # Initialize stratified k-fold
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    
    fold_accuracies = []
    fold_aucs = []
    all_y_true = []
    all_y_pred = []
    all_y_proba = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Train classifier
        clf = P300Classifier(
            classifier_type=classifier_type,
            n_components=n_components,
            random_state=random_state
        )
        clf.fit(X_train, y_train, cv_folds=0, verbose=False)
        
        # Predict
        y_pred_proba = clf.predict_proba(X_test)
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        # Compute metrics
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        fold_accuracies.append(acc)
        fold_aucs.append(auc)
        
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        all_y_proba.extend(y_pred_proba)
        
        logger.info(f"  Fold {fold+1}: Accuracy={acc:.3f}, AUC={auc:.3f}")
    
    # Overall metrics
    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)
    all_y_proba = np.array(all_y_proba)
    
    conf_matrix = confusion_matrix(all_y_true, all_y_pred)
    class_report = classification_report(all_y_true, all_y_pred, output_dict=True)
    
    results = {
        'accuracy': np.mean(fold_accuracies),
        'accuracy_std': np.std(fold_accuracies),
        'auc': np.mean(fold_aucs),
        'auc_std': np.std(fold_aucs),
        'confusion_matrix': conf_matrix,
        'classification_report': class_report,
        'fold_scores': {
            'accuracy': fold_accuracies,
            'auc': fold_aucs
        }
    }
    
    logger.info(f"Overall Accuracy: {results['accuracy']:.3f} (+/- {results['accuracy_std']:.3f})")
    logger.info(f"Overall AUC: {results['auc']:.3f} (+/- {results['auc_std']:.3f})")
    
    return results


# Example usage
if __name__ == "__main__":
    # Create synthetic P300 data
    np.random.seed(42)
    
    n_epochs = 200
    n_channels = 8
    n_times = 100
    
    X = np.random.randn(n_epochs, n_channels, n_times)
    y = np.random.randint(0, 2, n_epochs)
    
    # Add P300 signal to targets
    for i in range(n_epochs):
        if y[i] == 1:
            X[i, :, 30:50] += 2.0
    
    print(f"Synthetic data: X={X.shape}, y={y.shape}")
    print(f"Target ratio: {np.mean(y):.3f}")
    
    # Train classifier
    clf = P300Classifier(classifier_type='lda', n_components=2)
    clf.fit(X, y, cv_folds=5)
    
    # Predict
    y_proba = clf.predict_proba(X[:10])
    print(f"\nPredicted probabilities (first 10): {y_proba}")
    
    # Save and load
    clf.save('test_model.pkl')
    clf_loaded = P300Classifier.load('test_model.pkl')
    y_proba_loaded = clf_loaded.predict_proba(X[:10])
    print(f"Loaded model predictions: {y_proba_loaded}")
    print(f"Predictions match: {np.allclose(y_proba, y_proba_loaded)}")
    
    # Cross-validation
    results = cross_validate_subject(X, y, cv_folds=5)
    print(f"\nCross-validation results:")
    print(f"  Accuracy: {results['accuracy']:.3f}")
    print(f"  AUC: {results['auc']:.3f}")
    print(f"  Confusion matrix:\n{results['confusion_matrix']}")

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
Feature extraction for P300 classification.

This module provides xDAWN spatial filtering and feature vector generation
for P300 epochs.

This file is part of P300BCI-Speller-Cursor.
Copyright (c) 2025 Dakksh Gupta.
Licensed under the Apache License, Version 2.0. See LICENSE.

Author: Dakksh Gupta
Date: 2025-12-12
"""

import logging
from typing import Tuple, Optional
import numpy as np
from scipy import linalg as sla
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class XDAWNTransformer(BaseEstimator, TransformerMixin):
    """
    xDAWN spatial filter for P300 enhancement.
    
    xDAWN (eXtended Difference of Averages for eveNts) maximizes the signal-to-signal
    plus noise ratio (SSNR) for event-related potentials.
    
    Parameters
    ----------
    n_components : int
        Number of spatial filters to extract (default: 2)
    reg : float
        Regularization parameter for covariance matrix (default: 0.1)
        
    Attributes
    ----------
    filters_ : np.ndarray
        Spatial filters, shape (n_channels, n_components)
    patterns_ : np.ndarray
        Spatial patterns (inverse of filters)
        
    References
    ----------
    Rivet, B., Souloumiac, A., Attina, V., & Gibert, G. (2009).
    xDAWN algorithm to enhance evoked potentials: application to brain-computer interface.
    IEEE Transactions on Biomedical Engineering, 56(8), 2035-2043.
    """
    
    def __init__(self, n_components: int = 2, reg: float = 0.1):
        self.n_components = n_components
        self.reg = reg
        self.filters_ = None
        self.patterns_ = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'XDAWNTransformer':
        """
        Fit xDAWN spatial filters.
        
        Parameters
        ----------
        X : np.ndarray
            EEG epochs, shape (n_epochs, n_channels, n_times)
        y : np.ndarray
            Labels, shape (n_epochs,), 1 for target, 0 for non-target
            
        Returns
        -------
        self
        """
        n_epochs, n_channels, n_times = X.shape
        
        # Separate target and non-target epochs
        X_target = X[y == 1]
        X_nontarget = X[y == 0]
        
        # Compute average ERPs
        erp_target = np.mean(X_target, axis=0)  # (n_channels, n_times)
        erp_nontarget = np.mean(X_nontarget, axis=0)
        
        # Compute covariance matrices
        # Flatten epochs to (n_epochs, n_channels * n_times)
        X_flat = X.reshape(n_epochs, -1)
        
        # Total covariance
        C_total = np.cov(X_flat.T) + self.reg * np.eye(X_flat.shape[1])
        
        # Target signal covariance
        # Replicate ERP for each target epoch
        D_target = np.tile(erp_target.flatten(), (len(X_target), 1))
        C_target = np.cov(D_target.T) + self.reg * np.eye(D_target.shape[1])
        
        # Solve generalized eigenvalue problem
        # We want to maximize: w^T C_target w / w^T C_total w
        try:
            # Generalized eigenvalue problem: C_target v = lambda C_total v
            eigenvalues, eigenvectors = sla.eigh(C_target, C_total)
        except Exception:
            logger.warning("Generalized eigendecomposition failed, falling back to regular eigendecomposition")
            eigenvalues, eigenvectors = sla.eigh(C_target)
        
        # Sort by eigenvalues (descending)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Select top components
        # Reshape to (n_channels, n_times, n_components)
        filters_flat = eigenvectors[:, :self.n_components]
        
        # For simplicity, we'll use the spatial component only (average over time)
        # In practice, xDAWN filters are spatio-temporal
        # Here we simplify to spatial filters
        self.filters_ = filters_flat[:n_channels, :self.n_components]
        
        # Compute spatial patterns (inverse)
        try:
            self.patterns_ = np.linalg.pinv(self.filters_.T)
        except:
            self.patterns_ = self.filters_
        
        logger.info(f"xDAWN fitted: {n_channels} channels -> {self.n_components} components")
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply xDAWN spatial filters.
        
        Parameters
        ----------
        X : np.ndarray
            EEG epochs, shape (n_epochs, n_channels, n_times)
            
        Returns
        -------
        np.ndarray
            Transformed epochs, shape (n_epochs, n_components, n_times)
        """
        if self.filters_ is None:
            raise ValueError("Transformer not fitted. Call fit() first.")
        
        n_epochs, n_channels, n_times = X.shape
        
        # Apply spatial filters: (n_epochs, n_channels, n_times) @ (n_channels, n_components)
        X_transformed = np.zeros((n_epochs, self.n_components, n_times))
        
        for i in range(n_epochs):
            # X[i] is (n_channels, n_times)
            # filters_ is (n_channels, n_components)
            # Result: (n_components, n_times)
            X_transformed[i] = self.filters_.T @ X[i]
        
        return X_transformed


def fit_xdawn(
    epochs: np.ndarray,
    labels: np.ndarray,
    n_components: int = 2
) -> XDAWNTransformer:
    """
    Fit xDAWN spatial filter.
    
    Parameters
    ----------
    epochs : np.ndarray
        EEG epochs, shape (n_epochs, n_channels, n_times)
    labels : np.ndarray
        Binary labels (1=target, 0=non-target)
    n_components : int
        Number of spatial components (default: 2)
        
    Returns
    -------
    XDAWNTransformer
        Fitted xDAWN transformer
    """
    xdawn = XDAWNTransformer(n_components=n_components)
    xdawn.fit(epochs, labels)
    return xdawn


def epochs_to_feature_vector(
    epochs: np.ndarray,
    method: str = 'flatten',
    xdawn: Optional[XDAWNTransformer] = None,
    n_components: int = 2
) -> np.ndarray:
    """
    Convert epochs to feature vectors for classification.
    
    Parameters
    ----------
    epochs : np.ndarray
        EEG epochs, shape (n_epochs, n_channels, n_times)
    method : str
        Feature extraction method:
        - 'flatten': Flatten all channels and times
        - 'xdawn': Apply xDAWN spatial filtering then flatten
        - 'xdawn+flatten': xDAWN + flatten (alias)
        - 'downsample': Downsample time dimension and flatten
    xdawn : XDAWNTransformer, optional
        Pre-fitted xDAWN transformer (required if method contains 'xdawn')
    n_components : int
        Number of xDAWN components (used if xdawn not provided)
        
    Returns
    -------
    np.ndarray
        Feature vectors, shape (n_epochs, n_features)
    """
    n_epochs, n_channels, n_times = epochs.shape
    
    if method == 'flatten':
        # Simple flattening: (n_epochs, n_channels * n_times)
        features = epochs.reshape(n_epochs, -1)
    
    elif method in ['xdawn', 'xdawn+flatten']:
        if xdawn is None:
            raise ValueError("xdawn transformer required for xdawn method")
        
        # Apply xDAWN spatial filtering
        epochs_xdawn = xdawn.transform(epochs)
        # Flatten: (n_epochs, n_components * n_times)
        features = epochs_xdawn.reshape(n_epochs, -1)
    
    elif method == 'downsample':
        # Downsample time dimension (e.g., every 4th sample)
        downsample_factor = 4
        epochs_down = epochs[:, :, ::downsample_factor]
        features = epochs_down.reshape(n_epochs, -1)
    
    else:
        raise ValueError(f"Unknown feature extraction method: {method}")
    
    logger.info(f"Feature extraction ({method}): {epochs.shape} -> {features.shape}")
    
    return features


def extract_temporal_features(
    epochs: np.ndarray,
    feature_type: str = 'mean'
) -> np.ndarray:
    """
    Extract temporal features from epochs (mean, peak, etc.).
    
    Parameters
    ----------
    epochs : np.ndarray
        EEG epochs, shape (n_epochs, n_channels, n_times)
    feature_type : str
        'mean': Mean amplitude per channel
        'peak': Peak amplitude per channel
        'std': Standard deviation per channel
        'all': Concatenate all features
        
    Returns
    -------
    np.ndarray
        Features, shape (n_epochs, n_channels) or (n_epochs, n_channels * n_features)
    """
    if feature_type == 'mean':
        features = np.mean(epochs, axis=2)
    elif feature_type == 'peak':
        features = np.max(np.abs(epochs), axis=2)
    elif feature_type == 'std':
        features = np.std(epochs, axis=2)
    elif feature_type == 'all':
        feat_mean = np.mean(epochs, axis=2)
        feat_peak = np.max(np.abs(epochs), axis=2)
        feat_std = np.std(epochs, axis=2)
        features = np.concatenate([feat_mean, feat_peak, feat_std], axis=1)
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")
    
    return features


def create_feature_pipeline(
    n_components: int = 2,
    feature_method: str = 'xdawn+flatten'
) -> dict:
    """
    Create a feature extraction pipeline configuration.
    
    Parameters
    ----------
    n_components : int
        Number of xDAWN components
    feature_method : str
        Feature extraction method
        
    Returns
    -------
    dict
        Pipeline configuration
    """
    config = {
        'n_components': n_components,
        'feature_method': feature_method,
        'xdawn': None,  # Will be fitted during training
    }
    return config


# Example usage
if __name__ == "__main__":
    # Create synthetic P300 epochs
    np.random.seed(42)
    
    n_epochs = 100
    n_channels = 8
    n_times = 100  # 100 samples = 0.8s at 125 Hz
    
    # Generate synthetic data
    epochs = np.random.randn(n_epochs, n_channels, n_times)
    
    # Add P300-like signal to target epochs
    labels = np.random.randint(0, 2, n_epochs)
    for i in range(n_epochs):
        if labels[i] == 1:
            # Add positive deflection at ~300ms (sample 37)
            epochs[i, :, 30:50] += 2.0
    
    print(f"Synthetic data: {epochs.shape}")
    print(f"Target ratio: {np.mean(labels):.2f}")
    
    # Fit xDAWN
    xdawn = fit_xdawn(epochs, labels, n_components=2)
    print(f"xDAWN filters shape: {xdawn.filters_.shape}")
    
    # Transform epochs
    epochs_xdawn = xdawn.transform(epochs)
    print(f"Transformed epochs: {epochs_xdawn.shape}")
    
    # Extract features
    features = epochs_to_feature_vector(epochs, method='xdawn+flatten', xdawn=xdawn)
    print(f"Feature vectors: {features.shape}")
    
    # Temporal features
    feat_temporal = extract_temporal_features(epochs, feature_type='all')
    print(f"Temporal features: {feat_temporal.shape}")

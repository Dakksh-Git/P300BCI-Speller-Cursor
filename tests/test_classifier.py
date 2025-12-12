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
Unit tests for classifier module.

Run with: pytest tests/test_classifier.py -v
"""

import pytest
import numpy as np
import tempfile
from pathlib import Path
from src.classifier import P300Classifier, cross_validate_subject


@pytest.fixture
def synthetic_p300_data():
    """Create synthetic P300 epochs for testing."""
    np.random.seed(42)
    
    n_epochs = 100
    n_channels = 8
    n_times = 100  # 0.8s at 125 Hz
    
    # Generate epochs
    X = np.random.randn(n_epochs, n_channels, n_times)
    y = np.random.randint(0, 2, n_epochs)
    
    # Add P300-like signal to target epochs
    for i in range(n_epochs):
        if y[i] == 1:
            # Add positive deflection around 300ms (sample 37)
            X[i, :, 35:45] += 2.0
    
    return X, y


def test_classifier_initialization():
    """Test classifier can be initialized."""
    clf = P300Classifier(classifier_type='lda', n_components=2)
    
    assert clf.classifier_type == 'lda'
    assert clf.n_components == 2
    assert clf.is_fitted == False


def test_classifier_fit(synthetic_p300_data):
    """Test classifier training."""
    X, y = synthetic_p300_data
    
    clf = P300Classifier(classifier_type='lda', n_components=2)
    clf.fit(X, y, cv_folds=0, verbose=False)
    
    assert clf.is_fitted == True
    assert clf.model is not None
    assert clf.xdawn is not None


def test_classifier_predict_proba(synthetic_p300_data):
    """Test probability prediction."""
    X, y = synthetic_p300_data
    
    clf = P300Classifier(classifier_type='lda')
    clf.fit(X, y, cv_folds=0, verbose=False)
    
    proba = clf.predict_proba(X[:10])
    
    assert proba.shape == (10,)
    assert np.all(proba >= 0) and np.all(proba <= 1)


def test_classifier_predict(synthetic_p300_data):
    """Test binary prediction."""
    X, y = synthetic_p300_data
    
    clf = P300Classifier(classifier_type='lda')
    clf.fit(X, y, cv_folds=0, verbose=False)
    
    y_pred = clf.predict(X[:10], threshold=0.5)
    
    assert y_pred.shape == (10,)
    assert np.all((y_pred == 0) | (y_pred == 1))


def test_classifier_save_load(synthetic_p300_data):
    """Test saving and loading classifier."""
    X, y = synthetic_p300_data
    
    clf = P300Classifier(classifier_type='lda')
    clf.fit(X, y, cv_folds=0, verbose=False)
    
    # Save to temp file
    with tempfile.TemporaryDirectory() as tmpdir:
        model_path = Path(tmpdir) / "test_model.pkl"
        clf.save(str(model_path))
        
        # Load
        clf_loaded = P300Classifier.load(str(model_path))
        
        # Compare predictions
        proba_original = clf.predict_proba(X[:10])
        proba_loaded = clf_loaded.predict_proba(X[:10])
        
        np.testing.assert_array_almost_equal(proba_original, proba_loaded)


def test_classifier_without_xdawn(synthetic_p300_data):
    """Test classifier without xDAWN."""
    X, y = synthetic_p300_data
    
    clf = P300Classifier(use_xdawn=False)
    clf.fit(X, y, cv_folds=0, verbose=False)
    
    assert clf.xdawn is None
    assert clf.is_fitted == True


def test_classifier_logistic(synthetic_p300_data):
    """Test with logistic regression classifier."""
    X, y = synthetic_p300_data
    
    clf = P300Classifier(classifier_type='logistic')
    clf.fit(X, y, cv_folds=0, verbose=False)
    
    proba = clf.predict_proba(X[:10])
    assert proba.shape == (10,)


def test_cross_validate_subject(synthetic_p300_data):
    """Test cross-validation function."""
    X, y = synthetic_p300_data
    
    results = cross_validate_subject(
        X, y,
        classifier_type='lda',
        n_components=2,
        cv_folds=3,
        random_state=42
    )
    
    assert 'accuracy' in results
    assert 'auc' in results
    assert 'confusion_matrix' in results
    assert results['accuracy'] >= 0 and results['accuracy'] <= 1


def test_classifier_empty_data():
    """Test classifier behavior with minimal data."""
    X = np.random.randn(10, 4, 50)
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    
    clf = P300Classifier()
    clf.fit(X, y, cv_folds=0, verbose=False)
    
    assert clf.is_fitted == True


def test_predict_before_fit():
    """Test that prediction before fit raises error."""
    clf = P300Classifier()
    X = np.random.randn(10, 4, 50)
    
    with pytest.raises(ValueError):
        clf.predict_proba(X)


if __name__ == "__main__":
    pytest.main([__file__, '-v'])

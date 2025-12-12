"""
Unit tests for mapping module.

Run with: pytest tests/test_mapping.py -v
"""

import pytest
import numpy as np
from src.mapping import (
    stimulus_to_bin,
    aggregate_scores_to_direction,
    get_direction_vector,
    move_cursor
)


def test_stimulus_to_bin_rows():
    """Test row stimulus mapping."""
    assert stimulus_to_bin(0, is_row=True) == 'UP'
    assert stimulus_to_bin(1, is_row=True) == 'UP'
    assert stimulus_to_bin(2, is_row=True) == 'OTHER'
    assert stimulus_to_bin(3, is_row=True) == 'OTHER'
    assert stimulus_to_bin(4, is_row=True) == 'DOWN'
    assert stimulus_to_bin(5, is_row=True) == 'DOWN'


def test_stimulus_to_bin_cols():
    """Test column stimulus mapping."""
    assert stimulus_to_bin(0, is_row=False) == 'LEFT'
    assert stimulus_to_bin(1, is_row=False) == 'LEFT'
    assert stimulus_to_bin(2, is_row=False) == 'OTHER'
    assert stimulus_to_bin(3, is_row=False) == 'OTHER'
    assert stimulus_to_bin(4, is_row=False) == 'RIGHT'
    assert stimulus_to_bin(5, is_row=False) == 'RIGHT'


def test_aggregate_scores_up():
    """Test aggregation favoring UP direction."""
    stimulus_scores = [
        (0, True, 0.9),   # Row 0 -> UP
        (1, True, 0.8),   # Row 1 -> UP
        (4, True, 0.2),   # Row 4 -> DOWN
        (5, True, 0.1),   # Row 5 -> DOWN
        (0, False, 0.3),  # Col 0 -> LEFT
        (4, False, 0.4),  # Col 4 -> RIGHT
    ]
    
    direction, scores = aggregate_scores_to_direction(stimulus_scores)
    
    assert direction == 'UP'
    assert scores['UP'] > scores['DOWN']
    assert scores['UP'] > scores['LEFT']
    assert scores['UP'] > scores['RIGHT']


def test_aggregate_scores_right():
    """Test aggregation favoring RIGHT direction."""
    stimulus_scores = [
        (0, True, 0.3),   # Row 0 -> UP
        (4, True, 0.2),   # Row 4 -> DOWN
        (0, False, 0.2),  # Col 0 -> LEFT
        (4, False, 0.9),  # Col 4 -> RIGHT
        (5, False, 0.8),  # Col 5 -> RIGHT
    ]
    
    direction, scores = aggregate_scores_to_direction(stimulus_scores)
    
    assert direction == 'RIGHT'
    assert scores['RIGHT'] > scores['LEFT']


def test_aggregate_scores_empty():
    """Test aggregation with no stimulus scores."""
    stimulus_scores = []
    
    direction, scores = aggregate_scores_to_direction(stimulus_scores)
    
    # Should return a direction even if all scores are 0
    assert direction in ['UP', 'DOWN', 'LEFT', 'RIGHT']
    assert all(v == 0.0 for v in scores.values())


def test_get_direction_vector():
    """Test direction to vector conversion."""
    assert get_direction_vector('UP') == (0, -1)
    assert get_direction_vector('DOWN') == (0, 1)
    assert get_direction_vector('LEFT') == (-1, 0)
    assert get_direction_vector('RIGHT') == (1, 0)
    assert get_direction_vector('OTHER') == (0, 0)


def test_move_cursor():
    """Test cursor movement."""
    pos = (400, 300)
    
    # Move up
    new_pos = move_cursor(pos, 'UP', step_size=50)
    assert new_pos == (400, 250)
    
    # Move right
    new_pos = move_cursor(pos, 'RIGHT', step_size=50)
    assert new_pos == (450, 300)
    
    # Move down
    new_pos = move_cursor(pos, 'DOWN', step_size=50)
    assert new_pos == (400, 350)
    
    # Move left
    new_pos = move_cursor(pos, 'LEFT', step_size=50)
    assert new_pos == (350, 300)


def test_aggregate_mixed_scores():
    """Test aggregation with mixed positive and negative scores."""
    stimulus_scores = [
        (0, True, 0.6),
        (1, True, 0.7),
        (2, True, -0.1),
        (3, True, -0.2),
        (4, True, 0.3),
        (5, True, 0.2),
    ]
    
    direction, scores = aggregate_scores_to_direction(stimulus_scores)
    
    # UP should win with 0.65 average
    assert direction == 'UP'


if __name__ == "__main__":
    pytest.main([__file__, '-v'])

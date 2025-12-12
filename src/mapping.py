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
Stimulus-to-direction mapping for cursor control.

This module implements Approach 2: mapping row/column stimuli to
4 directional bins (UP, DOWN, LEFT, RIGHT) and aggregating classifier scores.

This file is part of P300BCI-Speller-Cursor.
Copyright (c) 2025 Dakksh Gupta.
Licensed under the Apache License, Version 2.0. See LICENSE.

Author: Dakksh Gupta
Date: 2025-12-12
"""

import logging
from typing import Dict, List, Tuple, Optional
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Default mapping for 6x6 P300 speller grid
# NOTE: Default mapping uses Approach 2: stimulus->direction bins

DEFAULT_GRID_SIZE = 6  # 6 rows x 6 columns

# Direction bins for rows (0-5)
ROW_TO_DIRECTION = {
    0: 'UP',
    1: 'UP',
    2: 'OTHER',
    3: 'OTHER',
    4: 'DOWN',
    5: 'DOWN',
}

# Direction bins for columns (0-5)
COL_TO_DIRECTION = {
    0: 'LEFT',
    1: 'LEFT',
    2: 'OTHER',
    3: 'OTHER',
    4: 'RIGHT',
    5: 'RIGHT',
}


def stimulus_to_bin(
    stimulus_id: int,
    is_row: bool = True,
    custom_mapping: Optional[Dict] = None
) -> str:
    """
    Map stimulus ID to direction bin.
    
    Parameters
    ----------
    stimulus_id : int
        Stimulus ID (0-5 for default 6x6 grid)
    is_row : bool
        True if stimulus is a row, False if column
    custom_mapping : dict, optional
        Custom mapping dictionary (overrides default)
        
    Returns
    -------
    str
        Direction: 'UP', 'DOWN', 'LEFT', 'RIGHT', or 'OTHER'
        
    Notes
    -----
    Default mapping for 6x6 grid:
    - Rows 0-1 -> UP
    - Rows 4-5 -> DOWN
    - Rows 2-3 -> OTHER (unused for 4-direction control)
    - Cols 0-1 -> LEFT
    - Cols 4-5 -> RIGHT
    - Cols 2-3 -> OTHER
    """
    if custom_mapping is not None:
        return custom_mapping.get(stimulus_id, 'OTHER')
    
    if is_row:
        return ROW_TO_DIRECTION.get(stimulus_id, 'OTHER')
    else:
        return COL_TO_DIRECTION.get(stimulus_id, 'OTHER')


def aggregate_scores_to_direction(
    stimulus_scores: List[Tuple[int, bool, float]],
    custom_mapping: Optional[Dict] = None
) -> Tuple[str, Dict[str, float]]:
    """
    Aggregate classifier scores into direction bins.
    
    This function implements the core logic of Approach 2:
    1. Map each stimulus to its direction bin
    2. Sum/average scores within each bin
    3. Select direction with highest aggregate score
    
    Parameters
    ----------
    stimulus_scores : list of tuples
        List of (stimulus_id, is_row, score) tuples
        - stimulus_id: int, stimulus identifier (0-5 for rows/cols)
        - is_row: bool, True for row, False for column
        - score: float, classifier probability/score for this stimulus
    custom_mapping : dict, optional
        Custom stimulus->direction mapping
        
    Returns
    -------
    tuple
        (best_direction, direction_scores) where:
        - best_direction: str, direction with highest score
        - direction_scores: dict, scores for each direction
        
    Examples
    --------
    >>> scores = [(0, True, 0.8), (1, True, 0.6), (4, True, 0.3),
    ...           (0, False, 0.7), (2, False, 0.5)]
    >>> direction, score_dict = aggregate_scores_to_direction(scores)
    >>> print(direction)  # 'UP' (rows 0-1 have high scores)
    """
    # Initialize direction accumulators
    direction_scores = {
        'UP': [],
        'DOWN': [],
        'LEFT': [],
        'RIGHT': [],
        'OTHER': []
    }
    
    # Aggregate scores by direction bin
    for stimulus_id, is_row, score in stimulus_scores:
        direction = stimulus_to_bin(stimulus_id, is_row, custom_mapping)
        direction_scores[direction].append(score)
    
    # Compute aggregate score per direction (mean)
    direction_aggregates = {}
    for direction, scores in direction_scores.items():
        if len(scores) > 0:
            # Use mean as aggregate (could also use sum, max, etc.)
            direction_aggregates[direction] = np.mean(scores)
        else:
            direction_aggregates[direction] = 0.0
    
    # Select best direction (excluding 'OTHER')
    valid_directions = ['UP', 'DOWN', 'LEFT', 'RIGHT']
    best_direction = max(
        valid_directions,
        key=lambda d: direction_aggregates[d]
    )
    
    logger.debug(f"Direction scores: {direction_aggregates}")
    logger.debug(f"Best direction: {best_direction}")
    
    return best_direction, direction_aggregates


def create_custom_mapping(
    grid_rows: int = 6,
    grid_cols: int = 6,
    up_rows: List[int] = [0, 1],
    down_rows: List[int] = [4, 5],
    left_cols: List[int] = [0, 1],
    right_cols: List[int] = [4, 5]
) -> Dict:
    """
    Create custom stimulus-to-direction mapping.
    
    Parameters
    ----------
    grid_rows : int
        Number of rows in grid
    grid_cols : int
        Number of columns in grid
    up_rows : list
        Row indices for UP direction
    down_rows : list
        Row indices for DOWN direction
    left_cols : list
        Column indices for LEFT direction
    right_cols : list
        Column indices for RIGHT direction
        
    Returns
    -------
    dict
        Custom mapping dictionary
    """
    mapping = {}
    
    # Map rows
    for i in range(grid_rows):
        if i in up_rows:
            mapping[(i, True)] = 'UP'
        elif i in down_rows:
            mapping[(i, True)] = 'DOWN'
        else:
            mapping[(i, True)] = 'OTHER'
    
    # Map columns
    for i in range(grid_cols):
        if i in left_cols:
            mapping[(i, False)] = 'LEFT'
        elif i in right_cols:
            mapping[(i, False)] = 'RIGHT'
        else:
            mapping[(i, False)] = 'OTHER'
    
    return mapping


def simulate_sequence_selection(
    stimulus_probs: np.ndarray,
    stimulus_ids: List[int],
    stimulus_types: List[bool],
    n_repetitions: int = 1
) -> Tuple[str, Dict]:
    """
    Simulate direction selection for a complete sequence.
    
    In P300 speller, each character selection involves multiple repetitions
    of row/column flashes. This function aggregates across repetitions.
    
    Parameters
    ----------
    stimulus_probs : np.ndarray
        Classifier probabilities for each stimulus, shape (n_stimuli,)
    stimulus_ids : list
        Stimulus IDs (0-5 for each flash)
    stimulus_types : list
        True for row, False for column
    n_repetitions : int
        Number of flash repetitions (default: 1)
        
    Returns
    -------
    tuple
        (selected_direction, direction_scores)
    """
    # Build stimulus scores list
    stimulus_scores = []
    for stim_id, stim_type, prob in zip(stimulus_ids, stimulus_types, stimulus_probs):
        stimulus_scores.append((stim_id, stim_type, prob))
    
    # Aggregate to direction
    direction, scores = aggregate_scores_to_direction(stimulus_scores)
    
    return direction, scores


def evaluate_direction_accuracy(
    predicted_directions: List[str],
    true_directions: List[str]
) -> Dict[str, float]:
    """
    Evaluate direction prediction accuracy.
    
    Parameters
    ----------
    predicted_directions : list
        Predicted directions
    true_directions : list
        Ground truth directions
        
    Returns
    -------
    dict
        Metrics: accuracy, per-direction precision/recall
    """
    from sklearn.metrics import accuracy_score, classification_report
    
    accuracy = accuracy_score(true_directions, predicted_directions)
    
    report = classification_report(
        true_directions,
        predicted_directions,
        output_dict=True,
        zero_division=0
    )
    
    results = {
        'accuracy': accuracy,
        'report': report
    }
    
    return results


def get_direction_vector(direction: str) -> Tuple[int, int]:
    """
    Convert direction to (dx, dy) movement vector.
    
    Parameters
    ----------
    direction : str
        'UP', 'DOWN', 'LEFT', 'RIGHT'
        
    Returns
    -------
    tuple
        (dx, dy) movement vector
    """
    vectors = {
        'UP': (0, -1),
        'DOWN': (0, 1),
        'LEFT': (-1, 0),
        'RIGHT': (1, 0),
        'OTHER': (0, 0)
    }
    return vectors.get(direction, (0, 0))


def move_cursor(
    current_pos: Tuple[int, int],
    direction: str,
    step_size: int = 50
) -> Tuple[int, int]:
    """
    Update cursor position based on direction.
    
    Parameters
    ----------
    current_pos : tuple
        Current (x, y) position
    direction : str
        Movement direction
    step_size : int
        Pixels to move (default: 50)
        
    Returns
    -------
    tuple
        New (x, y) position
    """
    x, y = current_pos
    dx, dy = get_direction_vector(direction)
    
    new_x = x + dx * step_size
    new_y = y + dy * step_size
    
    return (new_x, new_y)


# Example usage
if __name__ == "__main__":
    # Example 1: Map individual stimulus
    print("Example 1: Stimulus to bin mapping")
    for i in range(6):
        row_dir = stimulus_to_bin(i, is_row=True)
        col_dir = stimulus_to_bin(i, is_row=False)
        print(f"  Row {i} -> {row_dir}, Col {i} -> {col_dir}")
    
    # Example 2: Aggregate scores
    print("\nExample 2: Aggregate scores to direction")
    # Simulate a sequence: rows 0,1 have high scores (UP direction)
    stimulus_scores = [
        (0, True, 0.85),   # Row 0, high score -> UP
        (1, True, 0.80),   # Row 1, high score -> UP
        (2, True, 0.35),   # Row 2, low score
        (3, True, 0.30),   # Row 3, low score
        (4, True, 0.25),   # Row 4, low score -> DOWN
        (5, True, 0.28),   # Row 5, low score -> DOWN
        (0, False, 0.45),  # Col 0, medium score -> LEFT
        (1, False, 0.40),  # Col 1, medium score -> LEFT
        (2, False, 0.50),  # Col 2, medium score
        (3, False, 0.48),  # Col 3, medium score
        (4, False, 0.35),  # Col 4, low score -> RIGHT
        (5, False, 0.32),  # Col 5, low score -> RIGHT
    ]
    
    direction, scores = aggregate_scores_to_direction(stimulus_scores)
    print(f"  Best direction: {direction}")
    print(f"  Direction scores: {scores}")
    
    # Example 3: Cursor movement
    print("\nExample 3: Cursor movement")
    pos = (400, 300)  # Center of 800x600 screen
    print(f"  Start position: {pos}")
    
    for cmd in ['UP', 'RIGHT', 'DOWN', 'LEFT']:
        pos = move_cursor(pos, cmd, step_size=50)
        print(f"  After {cmd}: {pos}")

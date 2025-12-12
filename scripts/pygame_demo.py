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
Pygame-based P300 BCI Cursor Control Demo with Real-time 2D Visualization.

This script provides a graphical demonstration of the P300 BCI system using pygame,
showing the cursor moving through the character grid based on P300 signal predictions.

Features:
- Real-time 2D cursor movement visualization
- Color-coded confidence feedback
- Row/column flash animation
- Trial-by-trial results display
- Selected character history

Usage:
    python scripts/pygame_demo.py --subject B --n-trials 10
    python scripts/pygame_demo.py --subject A --n-trials 20 --speed fast

Author: Dakksh Gupta
Date: 2025-12-12
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import json
from datetime import datetime
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_subject, extract_stimulus_events, generate_epoch_iterator
from src.preprocess import preprocess_epoch
from src.classifier import P300Classifier
from src.utils import (
    aggregate_probabilities_improved,
    select_direction_with_confidence,
    apply_confirmation_logic
)

import pygame
import time

# Calibrated parameters
CALIBRATED_PARAMS = {
    'A': {
        'threshold': 0.020,
        'aggregation': 'top_k_mean',
        'top_k': 10,
        'normalize': True,
        'confidence_method': 'max_difference',
        'confirmations': 2,
        'max_cycles': 3
    },
    'B': {
        'threshold': 0.020,
        'aggregation': 'top_k_mean',
        'top_k': 10,
        'normalize': True,
        'confidence_method': 'max_difference',
        'confirmations': 2,
        'max_cycles': 3
    }
}

# Character grid
CHARACTER_GRID = [
    ['A', 'B', 'C', 'D', 'E', 'F'],
    ['G', 'H', 'I', 'J', 'K', 'L'],
    ['M', 'N', 'O', 'P', 'Q', 'R'],
    ['S', 'T', 'U', 'V', 'W', 'X'],
    ['Y', 'Z', '1', '2', '3', '4'],
    ['5', '6', '7', '8', '9', '_']
]

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (128, 128, 128)
LIGHT_GRAY = (200, 200, 200)
DARK_GRAY = (64, 64, 64)
GREEN = (0, 255, 0)
LIGHT_GREEN = (144, 238, 144)
RED = (255, 0, 0)
LIGHT_RED = (255, 160, 160)
BLUE = (0, 100, 255)
LIGHT_BLUE = (173, 216, 230)
YELLOW = (255, 255, 0)
ORANGE = (255, 165, 0)


class P300CursorDemo:
    """Pygame-based P300 cursor control demo."""
    
    def __init__(self, subject, n_trials=10, speed='normal'):
        self.subject = subject
        self.n_trials = n_trials
        self.speed = speed
        
        # Speed settings (delay in seconds)
        self.delays = {
            'slow': {'flash': 0.1, 'cycle': 0.5, 'trial': 1.0},
            'normal': {'flash': 0.05, 'cycle': 0.3, 'trial': 0.5},
            'fast': {'flash': 0.02, 'cycle': 0.15, 'trial': 0.3}
        }[speed]
        
        # Pygame setup
        pygame.init()
        self.screen_width = 1400
        self.screen_height = 800
        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
        pygame.display.set_caption(f'P300 BCI Cursor Control - Subject {subject}')
        
        # Fonts
        self.font_large = pygame.font.Font(None, 80)
        self.font_medium = pygame.font.Font(None, 48)
        self.font_small = pygame.font.Font(None, 32)
        self.font_tiny = pygame.font.Font(None, 24)
        
        # Grid layout
        self.grid_size = 6
        self.cell_size = 90
        self.grid_padding = 20
        self.grid_x = 50
        self.grid_y = 150
        
        # Cursor control area (right side)
        self.cursor_area_x = 900
        self.cursor_area_y = 150
        self.cursor_area_width = 450
        self.cursor_area_height = 450
        self.cursor_x = self.cursor_area_width // 2
        self.cursor_y = self.cursor_area_height // 2
        self.cursor_size = 30
        
        # State
        self.cursor_pos = [0, 0]
        self.selected_chars = []
        self.current_trial = 0
        self.success_count = 0
        self.forced_count = 0
        
        # Load model and data
        self.load_model_and_data()
        
    def load_model_and_data(self):
        """Load classifier model and test data."""
        model_path = f"models/wads2004_subject{self.subject}_top12_lda_xdawn6.pkl"
        cv_path = f"models/wads2004_subject{self.subject}_top12_cv.json"
        
        self.clf = P300Classifier.load(model_path)
        
        with open(cv_path, 'r') as f:
            cv_data = json.load(f)
        self.picks = cv_data.get('picks', 'all')
        
        self.params = CALIBRATED_PARAMS[self.subject]
        
        # Load test data
        self.raw_dict = load_subject(self.subject, dataset='wads2004', train=False)
        self.events = extract_stimulus_events(self.raw_dict)
        
    def draw_grid(self, highlight_row=None, highlight_col=None, flash_intensity=0.0):
        """Draw the 6x6 character grid."""
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                x = self.grid_x + col * (self.cell_size + self.grid_padding)
                y = self.grid_y + row * (self.cell_size + self.grid_padding)
                
                # Determine cell color
                is_cursor = (row == self.cursor_pos[0] and col == self.cursor_pos[1])
                is_highlighted = (row == highlight_row or col == highlight_col)
                
                if is_cursor:
                    color = GREEN
                    border_color = DARK_GRAY
                    border_width = 5
                elif is_highlighted and flash_intensity > 0:
                    # Flash effect
                    intensity = int(flash_intensity * 80)
                    r = min(255, 173 + intensity)
                    g = min(255, 216 + intensity // 2)
                    b = min(255, 230)
                    color = (r, g, b)
                    border_color = BLUE
                    border_width = 3
                else:
                    color = LIGHT_GRAY
                    border_color = GRAY
                    border_width = 2
                
                # Draw cell
                pygame.draw.rect(self.screen, color, (x, y, self.cell_size, self.cell_size))
                pygame.draw.rect(self.screen, border_color, (x, y, self.cell_size, self.cell_size), border_width)
                
                # Draw character
                char = CHARACTER_GRID[row][col]
                text_color = BLACK if not is_cursor else WHITE
                text = self.font_large.render(char, True, text_color)
                text_rect = text.get_rect(center=(x + self.cell_size // 2, y + self.cell_size // 2))
                self.screen.blit(text, text_rect)
    
    def draw_info_panel(self, cycle_info=None, confidence_info=None):
        """Draw information panel at the top."""
        # Title
        title = self.font_medium.render(f'P300 BCI Demo - Subject {self.subject}', True, BLACK)
        self.screen.blit(title, (self.screen_width // 2 - title.get_width() // 2, 20))
        
        # Trial info
        trial_text = f"Trial: {self.current_trial + 1}/{self.n_trials}"
        trial_surf = self.font_small.render(trial_text, True, BLACK)
        self.screen.blit(trial_surf, (50, 80))
        
        # Success rate
        if self.current_trial > 0:
            success_rate = self.success_count / self.current_trial * 100
            success_text = f"Success: {self.success_count}/{self.current_trial} ({success_rate:.1f}%)"
            success_surf = self.font_small.render(success_text, True, GREEN if success_rate >= 90 else ORANGE)
            self.screen.blit(success_surf, (300, 80))
        
        # Cycle info
        if cycle_info:
            cycle_text = f"Cycle: {cycle_info['cycle']}/{self.params['max_cycles']}"
            cycle_surf = self.font_small.render(cycle_text, True, BLACK)
            self.screen.blit(cycle_surf, (600, 80))
        
        # Confidence info
        if confidence_info:
            conf_text = f"Confidence: {confidence_info['min_conf']:.3f}"
            conf_color = GREEN if confidence_info['meets_threshold'] else RED
            conf_surf = self.font_small.render(conf_text, True, conf_color)
            self.screen.blit(conf_surf, (850, 80))
    
    def draw_cursor_area(self):
        """Draw the cursor control area on the right side."""
        # Background
        pygame.draw.rect(self.screen, WHITE, 
                        (self.cursor_area_x, self.cursor_area_y, 
                         self.cursor_area_width, self.cursor_area_height))
        pygame.draw.rect(self.screen, DARK_GRAY, 
                        (self.cursor_area_x, self.cursor_area_y, 
                         self.cursor_area_width, self.cursor_area_height), 3)
        
        # Title
        title = self.font_medium.render('Cursor Control', True, BLACK)
        self.screen.blit(title, (self.cursor_area_x + 100, self.cursor_area_y - 50))
        
        # Draw crosshair for reference
        center_x = self.cursor_area_x + self.cursor_area_width // 2
        center_y = self.cursor_area_y + self.cursor_area_height // 2
        pygame.draw.line(self.screen, LIGHT_GRAY, 
                        (center_x, self.cursor_area_y), 
                        (center_x, self.cursor_area_y + self.cursor_area_height), 1)
        pygame.draw.line(self.screen, LIGHT_GRAY, 
                        (self.cursor_area_x, center_y), 
                        (self.cursor_area_x + self.cursor_area_width, center_y), 1)
        
        # Draw cursor
        cursor_abs_x = self.cursor_area_x + self.cursor_x
        cursor_abs_y = self.cursor_area_y + self.cursor_y
        
        # Cursor outer circle (shadow)
        pygame.draw.circle(self.screen, DARK_GRAY, 
                          (cursor_abs_x + 2, cursor_abs_y + 2), 
                          self.cursor_size // 2)
        
        # Cursor inner circle
        pygame.draw.circle(self.screen, RED, 
                          (cursor_abs_x, cursor_abs_y), 
                          self.cursor_size // 2)
        pygame.draw.circle(self.screen, WHITE, 
                          (cursor_abs_x, cursor_abs_y), 
                          self.cursor_size // 2, 3)
        
        # Cursor center dot
        pygame.draw.circle(self.screen, WHITE, 
                          (cursor_abs_x, cursor_abs_y), 
                          4)
    
    def draw_selected_chars(self):
        """Draw selected characters at the bottom."""
        if not self.selected_chars:
            return
        
        # Background
        panel_y = self.screen_height - 120
        pygame.draw.rect(self.screen, LIGHT_GRAY, (0, panel_y, self.screen_width, 120))
        pygame.draw.rect(self.screen, GRAY, (0, panel_y, self.screen_width, 120), 3)
        
        # Title
        title = self.font_small.render('Selected Characters:', True, BLACK)
        self.screen.blit(title, (50, panel_y + 20))
        
        # Characters
        char_string = ''.join(self.selected_chars)
        chars_surf = self.font_medium.render(char_string, True, BLUE)
        self.screen.blit(chars_surf, (50, panel_y + 60))
    
    def animate_cursor_movement(self):
        """Animate cursor movement with smooth transition."""
        for _ in range(5):
            self.screen.fill(WHITE)
            self.draw_grid()
            self.draw_cursor_area()
            self.draw_info_panel()
            self.draw_selected_chars()
            pygame.display.flip()
            time.sleep(0.02)
    
    def draw_status_message(self, message, color=BLACK):
        """Draw status message."""
        y = self.grid_y + self.grid_size * (self.cell_size + self.grid_padding) + 30
        msg_surf = self.font_medium.render(message, True, color)
        self.screen.blit(msg_surf, (self.grid_x, y))
    
    def animate_flash(self, row_id=None, col_id=None):
        """Animate a row or column flash."""
        for intensity in [0.3, 0.6, 0.9, 0.6, 0.3]:
            self.screen.fill(WHITE)
            self.draw_grid(highlight_row=row_id, highlight_col=col_id, flash_intensity=intensity)
            self.draw_cursor_area()
            self.draw_info_panel()
            self.draw_selected_chars()
            pygame.display.flip()
            time.sleep(self.delays['flash'])
            
            # Check for quit
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
        
        return True
    
    def move_cursor(self, row, col):
        """Move cursor based on predicted row and column."""
        # Map grid position to cursor movement
        # Row affects vertical (Y): 0=up, 5=down
        # Col affects horizontal (X): 0=left, 5=right
        
        step_size = 60  # Pixels per step
        
        # Calculate new position
        # Row 0-2 = move up, Row 3-5 = move down
        if row < 2:
            self.cursor_y = max(self.cursor_size // 2, self.cursor_y - step_size)
        elif row > 3:
            self.cursor_y = min(self.cursor_area_height - self.cursor_size // 2, 
                               self.cursor_y + step_size)
        
        # Col 0-2 = move left, Col 3-5 = move right
        if col < 2:
            self.cursor_x = max(self.cursor_size // 2, self.cursor_x - step_size)
        elif col > 3:
            self.cursor_x = min(self.cursor_area_width - self.cursor_size // 2, 
                               self.cursor_x + step_size)
        
        # Animate the movement
        self.animate_cursor_movement()
    
    def process_trial(self, trial_idx):
        """Process one trial with visualization."""
        # Get trial events
        events_per_trial = 180
        start_idx = trial_idx * events_per_trial
        end_idx = start_idx + events_per_trial
        trial_events = self.events[start_idx:end_idx]
        
        # Generate epochs
        epoch_gen = generate_epoch_iterator(self.raw_dict, trial_events, tmin=-0.2, tmax=0.8, picks=self.picks)
        
        epochs = []
        for epoch, metadata in epoch_gen:
            epochs.append(epoch)
        
        X = np.stack(epochs, axis=0)
        
        # Preprocess
        X_processed = []
        for epoch in X:
            epoch_prep, _ = preprocess_epoch(epoch, self.raw_dict['sfreq'], target_sfreq=128)
            X_processed.append(epoch_prep)
        X = np.stack(X_processed, axis=0)
        
        # Predict
        probs = self.clf.predict_proba(X)
        if probs.ndim == 2:
            probs = probs[:, 1]
        
        # Map to events
        event_probs = {i: probs[i] for i in range(min(len(epochs), len(trial_events)))}
        
        # Group by stimulus
        stim_probs = defaultdict(list)
        for event_idx, (onset, stim_id, row_or_col, target) in enumerate(trial_events):
            if event_idx in event_probs:
                stim_probs[stim_id].append(event_probs[event_idx])
        
        # Visualize flashes (show a few representative ones)
        self.screen.fill(WHITE)
        self.draw_grid()
        self.draw_cursor_area()
        self.draw_info_panel()
        self.draw_selected_chars()
        self.draw_status_message("Processing P300 signals...", BLUE)
        pygame.display.flip()
        time.sleep(self.delays['trial'])
        
        # Multi-cycle decision with visualization
        previous_predictions = []
        
        for cycle in range(1, self.params['max_cycles'] + 1):
            # Show cycle start
            self.screen.fill(WHITE)
            self.draw_grid()
            self.draw_cursor_area()
            self.draw_info_panel(cycle_info={'cycle': cycle})
            self.draw_selected_chars()
            self.draw_status_message(f"Cycle {cycle}: Analyzing row/column flashes...", BLUE)
            pygame.display.flip()
            
            # Animate some flashes
            for stim_id in range(12):
                if stim_id < 6:  # Row
                    if not self.animate_flash(row_id=stim_id):
                        return None
                else:  # Column
                    if not self.animate_flash(col_id=stim_id - 6):
                        return None
            
            # Aggregate probabilities
            aggregated = aggregate_probabilities_improved(
                stim_probs,
                method=self.params['aggregation'],
                top_k=self.params['top_k'],
                normalize=self.params['normalize']
            )
            
            row_scores = {sid: aggregated[sid] for sid in aggregated if sid < 6}
            col_scores = {sid: aggregated[sid] for sid in aggregated if sid >= 6}
            
            pred_row, pred_col, row_conf, col_conf, meets_threshold = select_direction_with_confidence(
                row_scores,
                col_scores,
                method=self.params['confidence_method'],
                threshold=self.params['threshold']
            )
            
            min_conf = min(row_conf, col_conf)
            
            # Show prediction
            self.screen.fill(WHITE)
            self.draw_grid(highlight_row=pred_row, highlight_col=pred_col, flash_intensity=0.5)
            self.draw_cursor_area()
            self.draw_info_panel(
                cycle_info={'cycle': cycle},
                confidence_info={'min_conf': min_conf, 'meets_threshold': meets_threshold}
            )
            self.draw_selected_chars()
            
            status = f"Predicted: Row {pred_row}, Col {pred_col} | Conf: {min_conf:.3f}"
            status_color = GREEN if meets_threshold else ORANGE
            self.draw_status_message(status, status_color)
            pygame.display.flip()
            time.sleep(self.delays['cycle'])
            
            # Check for quit
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return None
            
            current_prediction = (pred_row, pred_col, row_conf, col_conf, meets_threshold)
            
            confirmed_row, confirmed_col, is_confirmed = apply_confirmation_logic(
                current_prediction,
                previous_predictions,
                required_confirmations=self.params['confirmations']
            )
            
            if is_confirmed:
                # Map column from stimulus ID (6-11) to grid position (0-5)
                confirmed_col_mapped = confirmed_col - 6 if confirmed_col >= 6 else confirmed_col
                
                # Update grid cursor position
                self.cursor_pos = [confirmed_row, confirmed_col_mapped]
                
                # Move the cursor control
                self.move_cursor(confirmed_row, confirmed_col_mapped)
                
                # Flash confirmation
                for _ in range(3):
                    self.screen.fill(WHITE)
                    self.draw_grid()
                    self.draw_cursor_area()
                    self.draw_info_panel(confidence_info={'min_conf': min_conf, 'meets_threshold': True})
                    self.draw_selected_chars()
                    self.draw_status_message("✓ CONFIRMED!", GREEN)
                    pygame.display.flip()
                    time.sleep(0.15)
                    
                    self.screen.fill(WHITE)
                    self.draw_grid(highlight_row=confirmed_row, highlight_col=confirmed_col_mapped, flash_intensity=0.8)
                    self.draw_cursor_area()
                    self.draw_info_panel(confidence_info={'min_conf': min_conf, 'meets_threshold': True})
                    self.draw_selected_chars()
                    self.draw_status_message("✓ CONFIRMED!", GREEN)
                    pygame.display.flip()
                    time.sleep(0.15)
                
                char = CHARACTER_GRID[confirmed_row][confirmed_col_mapped]
                self.selected_chars.append(char)
                self.success_count += 1
                
                return {
                    'success': True,
                    'forced': False,
                    'cycles': cycle,
                    'confidence': min_conf,
                    'character': char
                }
            
            previous_predictions.append(current_prediction)
        
        # Forced decision
        pred_col_mapped = pred_col - 6 if pred_col >= 6 else pred_col
        self.cursor_pos = [pred_row, pred_col_mapped]
        
        # Move the cursor anyway for forced decision
        self.move_cursor(pred_row, pred_col_mapped)
        
        # Flash warning
        for _ in range(2):
            self.screen.fill(WHITE)
            self.draw_grid()
            self.draw_cursor_area()
            self.draw_info_panel()
            self.draw_selected_chars()
            self.draw_status_message("⚠ FORCED DECISION (low confidence)", RED)
            pygame.display.flip()
            time.sleep(0.2)
            
            self.screen.fill(WHITE)
            self.draw_grid(highlight_row=pred_row, highlight_col=pred_col_mapped, flash_intensity=0.5)
            self.draw_cursor_area()
            self.draw_info_panel()
            self.draw_selected_chars()
            self.draw_status_message("⚠ FORCED DECISION (low confidence)", RED)
            pygame.display.flip()
            time.sleep(0.2)
        
        char = CHARACTER_GRID[pred_row][pred_col_mapped]
        self.selected_chars.append(char)
        if meets_threshold:
            self.success_count += 1
        self.forced_count += 1
        
        return {
            'success': meets_threshold,
            'forced': True,
            'cycles': self.params['max_cycles'],
            'confidence': min_conf,
            'character': char
        }
    
    def run(self):
        """Run the demo."""
        clock = pygame.time.Clock()
        results = []
        
        # Show start screen
        self.screen.fill(WHITE)
        title = self.font_large.render('P300 BCI Cursor Control', True, BLACK)
        self.screen.blit(title, (self.screen_width // 2 - title.get_width() // 2, 200))
        
        subtitle = self.font_medium.render(f'Subject {self.subject} - {self.n_trials} Trials', True, BLUE)
        self.screen.blit(subtitle, (self.screen_width // 2 - subtitle.get_width() // 2, 300))
        
        start_text = self.font_small.render('Starting in 3 seconds...', True, GRAY)
        self.screen.blit(start_text, (self.screen_width // 2 - start_text.get_width() // 2, 400))
        
        pygame.display.flip()
        time.sleep(3)
        
        # Run trials
        running = True
        while running and self.current_trial < self.n_trials:
            # Process events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                    break
            
            if not running:
                break
            
            # Process trial
            result = self.process_trial(self.current_trial)
            
            if result is None:  # User quit
                running = False
                break
            
            results.append(result)
            self.current_trial += 1
            
            # Brief pause between trials
            time.sleep(self.delays['trial'])
        
        # Show final results
        if running:
            self.show_final_results(results)
        
        # Cleanup
        pygame.quit()
        
        return results
    
    def show_final_results(self, results):
        """Show final results screen."""
        self.screen.fill(WHITE)
        
        # Title
        title = self.font_large.render('Demo Complete!', True, GREEN)
        self.screen.blit(title, (self.screen_width // 2 - title.get_width() // 2, 100))
        
        # Stats
        success_rate = self.success_count / len(results) * 100 if results else 0
        forced_rate = self.forced_count / len(results) * 100 if results else 0
        avg_conf = np.mean([r['confidence'] for r in results]) if results else 0
        
        y = 220
        stats = [
            f"Trials: {len(results)}",
            f"Success Rate: {success_rate:.1f}% ({self.success_count}/{len(results)})",
            f"Forced Decisions: {forced_rate:.1f}% ({self.forced_count}/{len(results)})",
            f"Average Confidence: {avg_conf:.3f}",
            f"",
            f"Selected String: {''.join(self.selected_chars)}"
        ]
        
        for stat in stats:
            text = self.font_medium.render(stat, True, BLACK if stat else WHITE)
            self.screen.blit(text, (150, y))
            y += 60
        
        # Wait message
        wait_text = self.font_small.render('Close window to exit...', True, GRAY)
        self.screen.blit(wait_text, (self.screen_width // 2 - wait_text.get_width() // 2, 650))
        
        pygame.display.flip()
        
        # Wait for close
        waiting = True
        while waiting:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    waiting = False


def main():
    parser = argparse.ArgumentParser(description='Pygame-based P300 BCI Cursor Control Demo')
    
    parser.add_argument('--subject', type=str, required=True, choices=['A', 'B'],
                        help='Subject ID (A or B)')
    parser.add_argument('--n-trials', type=int, default=10,
                        help='Number of trials (default: 10)')
    parser.add_argument('--speed', type=str, default='normal', choices=['slow', 'normal', 'fast'],
                        help='Animation speed (default: normal)')
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print(f"P300 BCI Pygame Demo - Subject {args.subject}")
    print(f"{'='*60}")
    print(f"Trials: {args.n_trials}")
    print(f"Speed: {args.speed}")
    print(f"{'='*60}\n")
    
    demo = P300CursorDemo(
        subject=args.subject,
        n_trials=args.n_trials,
        speed=args.speed
    )
    
    results = demo.run()
    
    if results:
        print(f"\n{'='*60}")
        print(f"Demo completed successfully!")
        print(f"Success rate: {len([r for r in results if r['success']])}/{len(results)}")
        print(f"{'='*60}\n")
    else:
        print("\nDemo terminated by user.")


if __name__ == '__main__':
    main()

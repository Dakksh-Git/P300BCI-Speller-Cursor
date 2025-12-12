"""
Pygame client for P300 cursor control.

This client connects to the realtime server and displays cursor movement.

Usage:
    python -m src.pygame_client --host localhost --port 5000

Controls:
    - Arrow keys: Manual cursor movement (testing)
    - Space: Send test epoch to server
    - ESC: Quit

This file is part of P300BCI-Speller-Cursor.
Copyright (c) 2025 Dakksh Gupta.
Licensed under the Apache License, Version 2.0. See LICENSE.

Author: Dakksh Gupta
Date: 2025-12-12
"""

import argparse
import socket
import json
import logging
from typing import Tuple, Optional
import numpy as np

try:
    import pygame
except ImportError:
    print("ERROR: pygame not installed. Install with: pip install pygame")
    exit(1)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CursorClient:
    """
    Pygame client for cursor control.
    
    Parameters
    ----------
    host : str
        Server host address
    port : int
        Server port
    canvas_size : tuple
        (width, height) of display canvas
    """
    
    def __init__(
        self,
        host: str = 'localhost',
        port: int = 5000,
        canvas_size: Tuple[int, int] = (800, 600)
    ):
        self.host = host
        self.port = port
        self.canvas_size = canvas_size
        
        # Initialize pygame
        pygame.init()
        self.screen = pygame.display.set_mode(canvas_size)
        pygame.display.set_caption("P300 Cursor Control")
        self.clock = pygame.time.Clock()
        
        # Cursor state
        self.cursor_pos = [canvas_size[0] // 2, canvas_size[1] // 2]
        self.step_size = 50
        
        # Visual state
        self.last_direction = None
        self.direction_history = []
        self.confidence_history = []
        
        # Connection
        self.sock = None
        self.connected = False
        
        # Colors
        self.COLOR_BG = (20, 20, 40)
        self.COLOR_CURSOR = (255, 100, 100)
        self.COLOR_TEXT = (255, 255, 255)
        self.COLOR_TRAIL = (100, 100, 255)
        
        # Fonts
        self.font_large = pygame.font.Font(None, 48)
        self.font_small = pygame.font.Font(None, 24)
    
    def connect(self):
        """Connect to server."""
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.connect((self.host, self.port))
            self.sock.settimeout(1.0)  # 1 second timeout
            self.connected = True
            logger.info(f"Connected to server at {self.host}:{self.port}")
        except Exception as e:
            logger.error(f"Failed to connect to server: {e}")
            self.connected = False
    
    def disconnect(self):
        """Disconnect from server."""
        if self.sock:
            self.sock.close()
        self.connected = False
        logger.info("Disconnected from server")
    
    def send_request(self, request: dict) -> Optional[dict]:
        """Send request to server and get response."""
        if not self.connected:
            return None
        
        try:
            # Send request
            data = json.dumps(request).encode('utf-8')
            self.sock.sendall(data)
            
            # Receive response
            response_data = self.sock.recv(65536)
            response = json.loads(response_data.decode('utf-8'))
            
            return response
        
        except socket.timeout:
            logger.warning("Server response timeout")
            return None
        except Exception as e:
            logger.error(f"Communication error: {e}")
            self.connected = False
            return None
    
    def send_test_epoch(self):
        """Send synthetic test epoch to server."""
        # Generate synthetic epoch
        n_channels = 8
        n_samples = 100  # 0.8s at 125 Hz
        
        epoch = np.random.randn(n_channels, n_samples).tolist()
        
        request = {
            "cmd": "epoch",
            "epoch": epoch,
            "sfreq": 128.0,
            "stimulus_id": np.random.randint(0, 6),
            "is_row": bool(np.random.randint(0, 2))
        }
        
        response = self.send_request(request)
        
        if response:
            if 'direction' in response:
                self.process_direction(response)
            elif 'status' in response:
                logger.info(f"Server status: {response['status']}, buffer: {response.get('buffer_size', 0)}")
    
    def process_direction(self, response: dict):
        """Process direction response from server."""
        direction = response['direction']
        confidence = response.get('confidence', 0.0)
        scores = response.get('scores', {})
        
        logger.info(f"Direction: {direction}, Confidence: {confidence:.3f}")
        
        # Update cursor
        self.move_cursor(direction)
        
        # Store history
        self.last_direction = direction
        self.direction_history.append(direction)
        self.confidence_history.append(confidence)
        
        # Keep last 20
        if len(self.direction_history) > 20:
            self.direction_history.pop(0)
            self.confidence_history.pop(0)
    
    def move_cursor(self, direction: str):
        """Move cursor based on direction."""
        if direction == 'UP':
            self.cursor_pos[1] -= self.step_size
        elif direction == 'DOWN':
            self.cursor_pos[1] += self.step_size
        elif direction == 'LEFT':
            self.cursor_pos[0] -= self.step_size
        elif direction == 'RIGHT':
            self.cursor_pos[0] += self.step_size
        
        # Clamp to canvas
        self.cursor_pos[0] = max(0, min(self.canvas_size[0], self.cursor_pos[0]))
        self.cursor_pos[1] = max(0, min(self.canvas_size[1], self.cursor_pos[1]))
    
    def handle_keyboard(self, key):
        """Handle keyboard input."""
        if key == pygame.K_UP:
            self.move_cursor('UP')
        elif key == pygame.K_DOWN:
            self.move_cursor('DOWN')
        elif key == pygame.K_LEFT:
            self.move_cursor('LEFT')
        elif key == pygame.K_RIGHT:
            self.move_cursor('RIGHT')
        elif key == pygame.K_SPACE:
            # Send test epoch
            self.send_test_epoch()
        elif key == pygame.K_r:
            # Reset position
            self.cursor_pos = [self.canvas_size[0] // 2, self.canvas_size[1] // 2]
    
    def draw(self):
        """Draw everything on screen."""
        # Clear screen
        self.screen.fill(self.COLOR_BG)
        
        # Draw cursor
        pygame.draw.circle(
            self.screen,
            self.COLOR_CURSOR,
            self.cursor_pos,
            20
        )
        
        # Draw cursor outline
        pygame.draw.circle(
            self.screen,
            self.COLOR_TEXT,
            self.cursor_pos,
            20,
            2
        )
        
        # Draw status text
        y_offset = 10
        
        # Connection status
        status_text = "Connected" if self.connected else "Disconnected"
        status_color = (0, 255, 0) if self.connected else (255, 0, 0)
        text = self.font_small.render(f"Status: {status_text}", True, status_color)
        self.screen.blit(text, (10, y_offset))
        y_offset += 30
        
        # Cursor position
        text = self.font_small.render(f"Position: ({self.cursor_pos[0]}, {self.cursor_pos[1]})", True, self.COLOR_TEXT)
        self.screen.blit(text, (10, y_offset))
        y_offset += 30
        
        # Last direction
        if self.last_direction:
            text = self.font_large.render(f"Direction: {self.last_direction}", True, self.COLOR_TEXT)
            self.screen.blit(text, (10, y_offset))
            y_offset += 50
        
        # Last confidence
        if self.confidence_history:
            confidence = self.confidence_history[-1]
            text = self.font_small.render(f"Confidence: {confidence:.3f}", True, self.COLOR_TEXT)
            self.screen.blit(text, (10, y_offset))
            y_offset += 30
        
        # Direction history
        if self.direction_history:
            history_str = " ".join(self.direction_history[-10:])
            text = self.font_small.render(f"History: {history_str}", True, self.COLOR_TEXT)
            self.screen.blit(text, (10, y_offset))
        
        # Instructions
        instructions = [
            "Controls:",
            "Arrow keys: Manual movement",
            "Space: Send test epoch",
            "R: Reset position",
            "ESC: Quit"
        ]
        
        y_offset = self.canvas_size[1] - 150
        for instruction in instructions:
            text = self.font_small.render(instruction, True, (150, 150, 150))
            self.screen.blit(text, (10, y_offset))
            y_offset += 25
        
        # Update display
        pygame.display.flip()
    
    def run(self):
        """Main event loop."""
        # Try to connect
        self.connect()
        
        running = True
        
        while running:
            # Handle events
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    else:
                        self.handle_keyboard(event.key)
            
            # Draw
            self.draw()
            
            # Control frame rate
            self.clock.tick(30)  # 30 FPS
        
        # Cleanup
        self.disconnect()
        pygame.quit()
        logger.info("Client closed")


def main():
    parser = argparse.ArgumentParser(description="Pygame cursor control client")
    parser.add_argument('--host', type=str, default='localhost', help='Server host')
    parser.add_argument('--port', type=int, default=5000, help='Server port')
    parser.add_argument('--width', type=int, default=800, help='Canvas width')
    parser.add_argument('--height', type=int, default=600, help='Canvas height')
    
    args = parser.parse_args()
    
    client = CursorClient(
        host=args.host,
        port=args.port,
        canvas_size=(args.width, args.height)
    )
    
    client.run()


if __name__ == "__main__":
    main()

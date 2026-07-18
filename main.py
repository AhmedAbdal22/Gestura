"""
ASL Detection System - Main Application
Real-time ASL finger-spelling recognition with visual feedback.
"""

import cv2
import numpy as np
import time
import sys
from pathlib import Path

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent))

import config
from src.webcam import Webcam
from src.hand_tracker import HandTracker
from src.asl_classifier import ASLClassifier, ASLPredictor
from src.gesture_buffer import SmoothedGestureBuffer


class ASLDetector:
    """
    Main ASL detection application.
    Combines webcam, hand tracking, classification, and gesture buffering.
    """
    
    def __init__(self, model_path=None):
        """
        Initialize the ASL detector.
        
        Args:
            model_path: Path to trained model (default from config)
        """
        print("=" * 50)
        print("ASL Detection System")
        print("=" * 50)
        
        # Initialize components
        self.webcam = Webcam()
        self.tracker = HandTracker()
        self.buffer = SmoothedGestureBuffer()
        
        # Try to load model
        model_path = model_path or config.MODEL_PATH
        if Path(model_path).exists():
            self.classifier = ASLClassifier.load(model_path)
            self.model_loaded = True
            print(f"Model loaded: {model_path}")
        else:
            self.classifier = None
            self.model_loaded = False
            print(f"No model found at {model_path}")
            print("Run in demo mode (hand tracking only)")
        
        # FPS tracking
        self.fps_history = []
        self.last_time = time.time()
        
        print("=" * 50)
    
    def run(self):
        """Run the main detection loop."""
        print("\nControls:")
        print("  q - Quit")
        print("  c - Clear text")
        print("  SPACE - Add space (if no model)")
        print("")
        
        while True:
            # Read frame
            success, frame = self.webcam.read()
            if not success:
                print("Failed to read frame")
                break
            
            # Calculate FPS
            fps = self._calculate_fps()
            
            # Process hand tracking
            results = self.tracker.process(frame)
            landmarks = self.tracker.extract_normalized_landmarks(results)
            
            # Draw hand landmarks
            frame = self.tracker.draw_landmarks(frame, results)
            
            # Predict ASL letter
            letter = None
            confidence = 0.0
            
            if self.model_loaded and landmarks is not None:
                letter, confidence, _ = self.classifier.predict(landmarks)
            
            # Update gesture buffer
            buffer_state = self.buffer.update(letter, confidence)
            
            # Draw UI
            self._draw_ui(frame, fps, landmarks is not None, letter, confidence, buffer_state)
            
            # Display
            cv2.imshow('ASL Detection', frame)
            
            # Handle input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.buffer.clear()
            elif key == ord(' ') and not self.model_loaded:
                # Manual space in demo mode
                pass
        
        self.cleanup()
    
    def _calculate_fps(self):
        """Calculate current FPS."""
        current_time = time.time()
        fps = 1.0 / (current_time - self.last_time + 0.001)
        self.last_time = current_time
        
        self.fps_history.append(fps)
        if len(self.fps_history) > 30:
            self.fps_history.pop(0)
        
        return np.mean(self.fps_history)
    
    def _draw_ui(self, frame, fps, hand_detected, letter, confidence, buffer_state):
        """Draw the UI overlay."""
        h, w = frame.shape[:2]
        
        # Top panel - Status
        cv2.rectangle(frame, (0, 0), (w, 80), (30, 30, 30), -1)
        
        # FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Hand status
        hand_color = (0, 255, 0) if hand_detected else (0, 0, 255)
        hand_text = "Hand Detected" if hand_detected else "No Hand"
        cv2.putText(frame, hand_text, (10, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, hand_color, 2)
        
        # Model status
        if self.model_loaded:
            cv2.putText(frame, "Model: Ready", (10, 75),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        else:
            cv2.putText(frame, "Model: Not loaded", (10, 75),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        # Current prediction (right side)
        if letter and self.model_loaded:
            # Letter box
            box_x = w - 150
            box_size = 100
            cv2.rectangle(frame, (box_x, 10), (box_x + box_size, 10 + box_size), 
                         (50, 50, 50), -1)
            cv2.rectangle(frame, (box_x, 10), (box_x + box_size, 10 + box_size), 
                         (100, 100, 100), 2)
            
            # Letter
            cv2.putText(frame, letter.upper(), (box_x + 25, 85),
                       cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 255, 255), 3)
            
            # Confidence bar
            bar_y = 115
            bar_width = int(box_size * confidence)
            color = (0, 255, 0) if confidence > 0.8 else (0, 255, 255) if confidence > 0.5 else (0, 0, 255)
            cv2.rectangle(frame, (box_x, bar_y), (box_x + bar_width, bar_y + 10), color, -1)
            cv2.putText(frame, f"{confidence:.0%}", (box_x + box_size + 5, bar_y + 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Bottom panel - Text output
        panel_height = 100
        cv2.rectangle(frame, (0, h - panel_height), (w, h), (30, 30, 30), -1)
        
        # Pending letter with progress bar
        if buffer_state['pending_letter']:
            pending = buffer_state['pending_letter']
            progress = buffer_state['hold_progress']
            
            # Progress bar
            bar_y = h - panel_height + 15
            bar_width = int(200 * progress)
            cv2.rectangle(frame, (10, bar_y), (210, bar_y + 20), (50, 50, 50), -1)
            cv2.rectangle(frame, (10, bar_y), (10 + bar_width, bar_y + 20), (0, 200, 255), -1)
            cv2.putText(frame, f"Holding: {pending}", (220, bar_y + 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Current text
        text = buffer_state['full_text']
        if not text:
            text = "(waiting for signs...)"
            text_color = (100, 100, 100)
        else:
            text_color = (255, 255, 255)
        
        # Just confirmed indicator
        if buffer_state['just_confirmed']:
            confirmed = buffer_state['just_confirmed']
            cv2.putText(frame, f"+{confirmed}", (w - 50, h - panel_height + 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Wrap text if too long
        max_chars = 50
        if len(text) > max_chars:
            text = "..." + text[-(max_chars-3):]
        
        cv2.putText(frame, text, (10, h - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)
        
        # Controls hint
        cv2.putText(frame, "Q=Quit  C=Clear", (w - 150, h - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)
    
    def cleanup(self):
        """Release all resources."""
        self.webcam.release()
        self.tracker.close()
        cv2.destroyAllWindows()
        print("\nASL Detection stopped")


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(description='ASL Detection System')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to trained model')
    
    args = parser.parse_args()
    
    detector = ASLDetector(model_path=args.model)
    detector.run()


if __name__ == "__main__":
    main()

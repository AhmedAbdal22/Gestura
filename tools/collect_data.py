"""
ASL Data Collection Tool
Interactive tool to collect hand landmark data for each ASL letter.
"""

import cv2
import numpy as np
import pandas as pd
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.webcam import Webcam
from src.hand_tracker import HandTracker


class DataCollector:
    """
    Interactive data collection tool for ASL landmarks.
    Guides user through collecting samples for each letter.
    """
    
    def __init__(self):
        self.webcam = Webcam()
        self.tracker = HandTracker()
        self.data = []
        self.labels = []
        
        # Ensure data directory exists
        config.LANDMARKS_DIR.mkdir(parents=True, exist_ok=True)
        
        print("=" * 50)
        print("ASL Data Collection Tool")
        print("=" * 50)
        print(f"Classes: {config.ASL_CLASSES}")
        print(f"Samples per class: {config.SAMPLES_PER_CLASS}")
        print(f"Output: {config.LANDMARKS_DIR}")
        print("=" * 50)
    
    def collect_for_letter(self, letter, num_samples=None):
        """
        Collect samples for a specific letter.
        
        Args:
            letter: The ASL letter/gesture to collect
            num_samples: Number of samples (default from config)
            
        Returns:
            int: Number of samples collected
        """
        num_samples = num_samples or config.SAMPLES_PER_CLASS
        samples_collected = 0
        collecting = False
        countdown = 0
        countdown_start = 0
        
        print(f"\nCollecting '{letter}' - Press SPACE to start, 'q' to skip")
        
        while True:
            success, frame = self.webcam.read()
            if not success:
                break
            
            # Process hand tracking
            results = self.tracker.process(frame)
            frame = self.tracker.draw_landmarks(frame, results)
            
            # Get landmarks
            landmarks = self.tracker.extract_normalized_landmarks(results)
            hand_detected = landmarks is not None
            
            # Display status
            self._draw_ui(frame, letter, samples_collected, num_samples, 
                         hand_detected, collecting, countdown)
            
            cv2.imshow('ASL Data Collection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            # Handle key presses
            if key == ord('q'):
                print(f"Skipped '{letter}'")
                return samples_collected
            elif key == ord(' ') and not collecting:
                # Start countdown
                countdown = 3
                countdown_start = time.time()
            
            # Handle countdown
            if countdown > 0:
                elapsed = time.time() - countdown_start
                if elapsed >= 1:
                    countdown -= 1
                    countdown_start = time.time()
                    if countdown == 0:
                        collecting = True
                        print(f"Collecting '{letter}'...")
            
            # Collect samples
            if collecting and hand_detected:
                self.data.append(landmarks)
                self.labels.append(letter)
                samples_collected += 1
                
                if samples_collected >= num_samples:
                    print(f"Completed '{letter}': {samples_collected} samples")
                    return samples_collected
                
                # Small delay between samples
                time.sleep(config.COLLECTION_DELAY)
        
        return samples_collected
    
    def _draw_ui(self, frame, letter, collected, total, hand_detected, collecting, countdown):
        """Draw the collection UI overlay."""
        h, w = frame.shape[:2]
        
        # Background panel
        cv2.rectangle(frame, (0, 0), (w, 120), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, 0), (w, 120), (100, 100, 100), 2)
        
        # Letter being collected
        cv2.putText(frame, f"Letter: {letter}", (20, 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        
        # Progress bar
        bar_width = 300
        bar_x = 20
        bar_y = 60
        progress = collected / total if total > 0 else 0
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 20), (50, 50, 50), -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_width * progress), bar_y + 20), 
                     (0, 255, 0), -1)
        cv2.putText(frame, f"{collected}/{total}", (bar_x + bar_width + 10, bar_y + 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Hand detection status
        status_color = (0, 255, 0) if hand_detected else (0, 0, 255)
        status_text = "Hand Detected" if hand_detected else "No Hand"
        cv2.putText(frame, status_text, (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.6, status_color, 2)
        
        # Countdown
        if countdown > 0:
            cv2.putText(frame, str(countdown), (w//2 - 30, h//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 255, 255), 4)
        
        # Collection status
        if collecting:
            cv2.putText(frame, "COLLECTING...", (w//2 - 100, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Press SPACE to start", (w - 250, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        cv2.putText(frame, "Q = Skip letter", (w - 250, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    
    def collect_all(self, letters=None):
        """
        Collect samples for all (or specified) letters.
        
        Args:
            letters: List of letters to collect (default: all ASL classes)
        """
        letters = letters or config.ASL_CLASSES
        
        print(f"\nCollecting data for {len(letters)} classes")
        print("Instructions:")
        print("  1. Position your hand in the camera")
        print("  2. Make the sign for the letter shown")
        print("  3. Press SPACE to start collection")
        print("  4. Hold the sign steady while samples are collected")
        print("  5. Press 'q' to skip a letter")
        print("")
        
        for i, letter in enumerate(letters):
            print(f"\n[{i+1}/{len(letters)}] Next: '{letter}'")
            input("Press Enter when ready...")
            self.collect_for_letter(letter)
        
        self.save_data()
    
    def collect_quick(self, letters=None, samples_per_letter=50):
        """
        Quick collection mode - continuous collection without prompts.
        Good for rapid prototyping with fewer samples.
        """
        letters = letters or config.ASL_CLASSES[:5]  # Default to first 5 letters
        
        print(f"\nQuick Collection Mode")
        print(f"Letters: {letters}")
        print(f"Samples per letter: {samples_per_letter}")
        
        for letter in letters:
            self.collect_for_letter(letter, samples_per_letter)
        
        self.save_data()
    
    def save_data(self, filename=None):
        """Save collected data to CSV file."""
        if not self.data:
            print("No data to save!")
            return
        
        # Create DataFrame
        columns = [f"lm_{i}_{coord}" for i in range(21) for coord in ['x', 'y', 'z']]
        df = pd.DataFrame(self.data, columns=columns)
        df['label'] = self.labels
        
        # Generate filename
        if filename is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"asl_landmarks_{timestamp}.csv"
        
        filepath = config.LANDMARKS_DIR / filename
        df.to_csv(filepath, index=False)
        
        print(f"\nData saved to: {filepath}")
        print(f"Total samples: {len(df)}")
        print(f"Labels: {df['label'].value_counts().to_dict()}")
        
        return filepath
    
    def close(self):
        """Release resources."""
        self.webcam.release()
        self.tracker.close()
        cv2.destroyAllWindows()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def main():
    """Main entry point for data collection."""
    import argparse
    
    parser = argparse.ArgumentParser(description='ASL Data Collection Tool')
    parser.add_argument('--quick', action='store_true', 
                       help='Quick collection mode (fewer samples)')
    parser.add_argument('--letters', type=str, default=None,
                       help='Comma-separated list of letters to collect (e.g., A,B,C)')
    parser.add_argument('--samples', type=int, default=None,
                       help='Number of samples per letter')
    
    args = parser.parse_args()
    
    with DataCollector() as collector:
        letters = args.letters.split(',') if args.letters else None
        
        if args.quick:
            samples = args.samples or 50
            collector.collect_quick(letters, samples)
        else:
            if args.samples:
                config.SAMPLES_PER_CLASS = args.samples
            collector.collect_all(letters)


if __name__ == "__main__":
    main()

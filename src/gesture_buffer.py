"""
Gesture Buffer Module
Handles letter confirmation, word formation, and temporal smoothing.
"""

import time
from collections import deque
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import config


class GestureBuffer:
    """
    Manages gesture recognition over time.
    - Confirms letters when held steady
    - Builds words from confirmed letters
    - Handles SPACE and DELETE commands
    """
    
    def __init__(self, hold_time=None, confidence_threshold=None):
        """
        Initialize the gesture buffer.
        
        Args:
            hold_time: Seconds to hold a letter before confirming
            confidence_threshold: Minimum confidence to consider prediction
        """
        self.hold_time = hold_time or config.LETTER_HOLD_TIME
        self.confidence_threshold = confidence_threshold or config.CONFIDENCE_THRESHOLD
        
        # Current tracking state
        self.current_letter = None
        self.current_confidence = 0.0
        self.letter_start_time = None
        
        # Confirmed output
        self.current_word = ""
        self.confirmed_words = []
        
        # History for smoothing
        self.prediction_history = deque(maxlen=10)
    
    def update(self, letter, confidence):
        """
        Update buffer with new prediction.
        
        Args:
            letter: Predicted letter (or None)
            confidence: Prediction confidence
            
        Returns:
            dict with current state:
                - pending_letter: Letter being held
                - hold_progress: 0-1 progress toward confirmation
                - current_word: Word being built
                - just_confirmed: Letter that was just confirmed (or None)
        """
        result = {
            'pending_letter': None,
            'hold_progress': 0.0,
            'current_word': self.current_word,
            'just_confirmed': None,
            'full_text': self.get_full_text()
        }
        
        # Handle no detection or low confidence
        if letter is None or confidence < self.confidence_threshold:
            self._reset_pending()
            return result
        
        # Handle special gestures
        if letter == 'nothing':
            self._reset_pending()
            return result
        
        current_time = time.time()
        
        # Check if same letter is being held
        if letter == self.current_letter:
            # Calculate hold progress
            hold_duration = current_time - self.letter_start_time
            progress = min(1.0, hold_duration / self.hold_time)
            
            result['pending_letter'] = letter
            result['hold_progress'] = progress
            
            # Check if letter should be confirmed
            if hold_duration >= self.hold_time:
                confirmed = self._confirm_letter(letter)
                result['just_confirmed'] = confirmed
                result['current_word'] = self.current_word
                result['full_text'] = self.get_full_text()
        else:
            # New letter detected
            self.current_letter = letter
            self.current_confidence = confidence
            self.letter_start_time = current_time
            
            result['pending_letter'] = letter
            result['hold_progress'] = 0.0
        
        return result
    
    def _confirm_letter(self, letter):
        """Process a confirmed letter."""
        self._reset_pending()
        
        if letter == 'del':
            # Delete last character
            if self.current_word:
                self.current_word = self.current_word[:-1]
            return None
        elif letter == 'space':
            # Confirm current word and start new one
            if self.current_word:
                self.confirmed_words.append(self.current_word)
                self.current_word = ""
            return ' '
        else:
            # Add letter to current word
            self.current_word += letter
            return letter
    
    def _reset_pending(self):
        """Reset the pending letter state."""
        self.current_letter = None
        self.current_confidence = 0.0
        self.letter_start_time = None
    
    def get_full_text(self):
        """Get the complete text (confirmed words + current word)."""
        words = self.confirmed_words.copy()
        if self.current_word:
            words.append(self.current_word)
        return ' '.join(words)
    
    def clear(self):
        """Clear all state."""
        self._reset_pending()
        self.current_word = ""
        self.confirmed_words = []
    
    def backspace(self):
        """Delete the last character."""
        if self.current_word:
            self.current_word = self.current_word[:-1]
        elif self.confirmed_words:
            # Restore last word
            self.current_word = self.confirmed_words.pop()
            if self.current_word:
                self.current_word = self.current_word[:-1]


class SmoothedGestureBuffer(GestureBuffer):
    """
    Extended gesture buffer with prediction smoothing.
    Uses majority voting over recent predictions.
    """
    
    def __init__(self, hold_time=None, confidence_threshold=None, smoothing_window=None):
        super().__init__(hold_time, confidence_threshold)
        self.smoothing_window = smoothing_window or config.PREDICTION_SMOOTHING
        self.recent_predictions = deque(maxlen=self.smoothing_window)
    
    def update(self, letter, confidence):
        """Update with smoothed predictions."""
        # Add to history
        if letter is not None and confidence >= self.confidence_threshold:
            self.recent_predictions.append(letter)
        
        # Get smoothed prediction (majority vote)
        smoothed_letter = None
        if len(self.recent_predictions) >= self.smoothing_window // 2:
            from collections import Counter
            counts = Counter(self.recent_predictions)
            most_common = counts.most_common(1)[0]
            
            # Only use if it appears enough times
            if most_common[1] >= self.smoothing_window // 2:
                smoothed_letter = most_common[0]
        
        # Use smoothed prediction
        return super().update(smoothed_letter, confidence if smoothed_letter else 0)


def test_gesture_buffer():
    """Test the gesture buffer functionality."""
    print("Testing GestureBuffer...")
    
    buffer = SmoothedGestureBuffer(hold_time=0.3)
    
    # Simulate holding letter 'A' for 0.5 seconds
    import time
    
    print("\nSimulating: Hold 'A' for 0.5 seconds")
    start = time.time()
    while time.time() - start < 0.5:
        result = buffer.update('A', 0.9)
        print(f"  Progress: {result['hold_progress']:.2f}, "
              f"Pending: {result['pending_letter']}, "
              f"Confirmed: {result['just_confirmed']}")
        time.sleep(0.1)
    
    print(f"\nCurrent word: '{buffer.current_word}'")
    print(f"Full text: '{buffer.get_full_text()}'")
    
    # Add more letters
    print("\nAdding 'B', 'C', SPACE, 'D'...")
    for letter in ['B', 'C', 'space', 'D']:
        start = time.time()
        while time.time() - start < 0.4:
            result = buffer.update(letter, 0.9)
            time.sleep(0.1)
        print(f"  After '{letter}': {buffer.get_full_text()}")
    
    print("\nTest complete!")


if __name__ == "__main__":
    test_gesture_buffer()

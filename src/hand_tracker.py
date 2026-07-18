"""
Hand Tracker Module
MediaPipe-based hand landmark extraction for ASL recognition.
"""

import cv2
import numpy as np
import mediapipe as mp
import sys
from types import SimpleNamespace
sys.path.insert(0, str(__file__).rsplit('\\', 2)[0])

import config

# Try to use MediaPipe Tasks API when available (newer pip package exposes
# `mediapipe.tasks`). Fall back to the classic `mp.solutions` API when present.
USE_TASKS = False
try:
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    USE_TASKS = True
except Exception:
    USE_TASKS = False


class HandTracker:
    """
    Tracks hand landmarks using MediaPipe Hands.
    Extracts 21 landmarks (63 features) per hand.
    """
    
    def __init__(self, max_hands=None, detection_confidence=None, tracking_confidence=None):
        """
        Initialize the hand tracker.
        
        Args:
            max_hands: Maximum number of hands to detect
            detection_confidence: Minimum detection confidence threshold
            tracking_confidence: Minimum tracking confidence threshold
        """
        self.max_hands = max_hands or config.MP_MAX_HANDS
        self.detection_confidence = detection_confidence or config.MP_MIN_DETECTION_CONFIDENCE
        self.tracking_confidence = tracking_confidence or config.MP_MIN_TRACKING_CONFIDENCE
        
        # Initialize MediaPipe Hands (Tasks API or Solutions API)
        self.use_tasks = USE_TASKS
        if self.use_tasks:
            # Use hand_landmarker task model from local models directory (if present)
            model_path = str(config.MODELS_DIR / "hand_landmarker.task")
            base_opts = python.BaseOptions(model_asset_path=model_path)
            options = vision.HandLandmarkerOptions(
                base_options=base_opts,
                num_hands=self.max_hands,
                min_hand_detection_confidence=self.detection_confidence,
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            print(f"HandTracker (Tasks API) initialized using {model_path}")
        else:
            # Classic solutions API
            self.mp_hands = mp.solutions.hands
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles

            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_hands,
                min_detection_confidence=self.detection_detection_confidence if False else self.detection_confidence,
                min_tracking_confidence=self.tracking_confidence
            )
            print(f"HandTracker (Solutions API) initialized: max_hands={self.max_hands}, "
                  f"detection={self.detection_confidence}, tracking={self.tracking_confidence}")
    
    def process(self, frame):
        """
        Process a frame and detect hand landmarks.
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            results: MediaPipe hand detection results
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        return results
    
    def extract_landmarks(self, results):
        """
        Extract normalized landmark coordinates from detection results.
        
        Args:
            results: MediaPipe hand detection results
            
        Returns:
            numpy array of shape (63,) with x,y,z coords for 21 landmarks,
            or None if no hand detected
        """
        if not results.multi_hand_landmarks:
            return None
        
        # Get first hand's landmarks
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # Extract all 21 landmarks (x, y, z)
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.extend([lm.x, lm.y, lm.z])
        
        return np.array(landmarks, dtype=np.float32)
    
    def extract_normalized_landmarks(self, results):
        """
        Extract landmarks normalized relative to wrist position.
        This makes the features translation-invariant.
        
        Args:
            results: MediaPipe hand detection results
            
        Returns:
            numpy array of shape (63,) with normalized coords,
            or None if no hand detected
        """
        if not results.multi_hand_landmarks:
            return None
        
        hand_landmarks = results.multi_hand_landmarks[0]
        
        # Get wrist position (landmark 0) as reference
        wrist = hand_landmarks.landmark[0]
        wrist_x, wrist_y, wrist_z = wrist.x, wrist.y, wrist.z
        
        # Normalize all landmarks relative to wrist
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.extend([
                lm.x - wrist_x,
                lm.y - wrist_y,
                lm.z - wrist_z
            ])
        
        return np.array(landmarks, dtype=np.float32)
    
    def draw_landmarks(self, frame, results):
        """
        Draw hand landmarks on the frame.
        
        Args:
            frame: BGR image to draw on
            results: MediaPipe hand detection results
            
        Returns:
            frame with landmarks drawn
        """
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
        return frame
    
    def get_handedness(self, results):
        """
        Get which hand was detected (Left/Right).
        
        Args:
            results: MediaPipe hand detection results
            
        Returns:
            str: 'Left' or 'Right', or None if no hand
        """
        if results.multi_handedness:
            return results.multi_handedness[0].classification[0].label
        return None
    
    def close(self):
        """Release MediaPipe resources."""
        self.hands.close()
        print("HandTracker closed")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False


def test_hand_tracker():
    """Test hand tracking with live webcam feed."""
    from webcam import Webcam
    
    print("Testing hand tracker... Press 'q' to quit")
    
    with Webcam() as cam, HandTracker() as tracker:
        while True:
            success, frame = cam.read()
            if not success:
                break
            
            # Process frame
            results = tracker.process(frame)
            
            # Draw landmarks
            frame = tracker.draw_landmarks(frame, results)
            
            # Get and display landmark info
            landmarks = tracker.extract_normalized_landmarks(results)
            if landmarks is not None:
                hand = tracker.get_handedness(results)
                cv2.putText(frame, f"{hand} Hand - {len(landmarks)} features", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "No hand detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.putText(frame, "Press 'q' to quit", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Hand Tracker Test', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    cv2.destroyAllWindows()
    print("Hand tracker test complete")


if __name__ == "__main__":
    test_hand_tracker()

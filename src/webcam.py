"""
Webcam Capture Module
Handles video capture from webcam with frame preprocessing.
"""

import cv2
import sys
sys.path.insert(0, str(__file__).rsplit('\\', 2)[0])

import config


class Webcam:
    """Manages webcam capture and frame preprocessing."""
    
    def __init__(self, camera_id=None, width=None, height=None):
        """
        Initialize webcam capture.
        
        Args:
            camera_id: Camera device ID (default from config)
            width: Frame width (default from config)
            height: Frame height (default from config)
        """
        self.camera_id = camera_id if camera_id is not None else config.CAMERA_ID
        self.width = width or config.CAMERA_WIDTH
        self.height = height or config.CAMERA_HEIGHT
        
        self.cap = None
        self._initialize_capture()
    
    def _initialize_capture(self):
        """Initialize the video capture device."""
        self.cap = cv2.VideoCapture(self.camera_id)
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {self.camera_id}")
        
        # Set resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        
        print(f"Camera initialized: {self.width}x{self.height} @ {config.CAMERA_FPS}fps")
    
    def read(self, flip=True):
        """
        Read a frame from the webcam.
        
        Args:
            flip: If True, flip frame horizontally for mirror effect
            
        Returns:
            tuple: (success, frame) where frame is BGR numpy array
        """
        success, frame = self.cap.read()
        
        if success and flip:
            frame = cv2.flip(frame, 1)  # Horizontal flip
        
        return success, frame
    
    def release(self):
        """Release the webcam resource."""
        if self.cap:
            self.cap.release()
            print("Camera released")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False


def test_webcam():
    """Test webcam capture with live preview."""
    print("Testing webcam... Press 'q' to quit")
    
    with Webcam() as cam:
        while True:
            success, frame = cam.read()
            
            if not success:
                print("Failed to read frame")
                break
            
            # Add FPS display
            cv2.putText(frame, "Press 'q' to quit", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Webcam Test', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    
    cv2.destroyAllWindows()
    print("Webcam test complete")


if __name__ == "__main__":
    test_webcam()

import cv2
import easyocr
import re
import numpy as np

class ScoreboardDetector:
    def __init__(self, gpu=True):
        """
        Initializes the OCR reader. 
        Note: The first time this runs, it will download the EasyOCR model to your computer.
        """
        print("OCR Module: Loading Engine...")
        self.reader = easyocr.Reader(['en'], gpu=gpu)
        self.roi = None # Will store (x, y, w, h) of the scoreboard
        print("OCR Module: Engine Ready.")
        
    def calibrate(self, frame):
        """
        Examines a full video frame to automatically locate the scoreboard.
        It looks for a cricket score format (e.g., '123/4' or '123-4').
        Returns True if found and calibrated successfully.
        """
        print("OCR Module: Calibrating on anchor frame...")
        
        # 1. Run full-frame OCR
        results = self.reader.readtext(frame)
        
        # 2. Regex to find "Number followed by a slash or dash, followed by a Number"
        score_pattern = re.compile(r'\d+\s*[\/-]\s*\d+')
        
        for bbox, text, prob in results:
            if score_pattern.search(text):
                xs = [int(pt[0]) for pt in bbox]
                ys = [int(pt[1]) for pt in bbox]
                
                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)
                
                padding_x_left = 100
                padding_x_right = 100
                padding_y_top = 30
                padding_y_bottom = 30
                
                h, w = frame.shape[:2]
                
                final_x = max(0, x_min - padding_x_left)
                final_y = max(0, y_min - padding_y_top)
                final_w = min(w, x_max + padding_x_right) - final_x
                final_h = min(h, y_max + padding_y_bottom) - final_y
                
                self.roi = (final_x, final_y, final_w, final_h)
                
                print(f"OCR Module: ✅ Calibration successful! Score found: '{text}'")
                print(f"OCR Module: 🔒 Scoreboard ROI Locked at Coordinate Box: {self.roi}")
                return True
                
        print("OCR Module: ❌ Calibration failed. Could not find a recognizable score format in this frame.")
        return False

    def read_score(self, frame):
        """
        Highly optimized reading phase. Cuts out the pre-found ROI and runs OCR only on that tiny slice.
        """
        if not self.roi:
            raise ValueError("Detector has not been calibrated yet! Call calibrate() on a good frame first.")
            
        x, y, w, h = self.roi
        cropped_roi = frame[y:y+h, x:x+w]
        
        # Fast OCR directly on the slice
        results = self.reader.readtext(cropped_roi)
        # Return all text extracted from the scoreboard
        detected_text = [text for bbox, text, prob in results]
        return " | ".join(detected_text).strip()

    def read_overs(self, frame):
        """
        Runs OCR on the ROI and extracts the overs formatted as 'X.Y'.
        Returns the parsed float overs or None if not found.
        """
        if not self.roi:
            return None
            
        x, y, w, h = self.roi
        cropped_roi = frame[y:y+h, x:x+w]
        
        results = self.reader.readtext(cropped_roi)
        
        # Regex to find overs e.g. 14.3 or 49.5
        overs_pattern = re.compile(r'\b([0-4]?\d|50)\.[0-6]\b')
        
        for bbox, text, prob in results:
            # Replaces commas with dots just in case OCR reads 14,3 instead of 14.3
            text_cleaned = text.replace(',', '.')
            match = overs_pattern.search(text_cleaned)
            if match:
                try:
                    return float(match.group(0))
                except ValueError:
                    pass
        return None

def validate_highlight(frame_before, frame_after, detector):
    """
    Returns True if the highlight is confirmed (i.e., we detected a score or wicket change), False otherwise.
    Since we don't need to specifically group it by type of event right now, any textual difference 
    in the scoreboard after OCR indicates a real event.
    """
    try:
        if not detector.roi:
            success = detector.calibrate(frame_before)
            if not success:
                print("OCR Validation: Could not calibrate scoreboard ROI. Assuming false positive.")
                return False
                
        text_before = detector.read_score(frame_before)
        text_after = detector.read_score(frame_after)
        
        # We need something to compare against
        if text_before == "":
            print("OCR Validation: Couldn't read score on 'before' frame.")
            return False

        if text_before != text_after and len(text_after) > 0:
            print(f"OCR Validation: Match! Score changed from '{text_before}' to '{text_after}'")
            return True
        else:
            print(f"OCR Validation: Failed. Score unchanged ('{text_before}' vs '{text_after}')")
            return False
            
    except Exception as e:
        print(f"OCR Validation failed with error: {e}")
        return False

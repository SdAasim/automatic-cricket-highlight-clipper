import cv2
import numpy as np
import tensorflow as tf
import os

def detect_deliveries(video_path, model_path='cricket_runup_final.h5', fps_to_sample=2, threshold=0.5):
    """
    Detects deliveries in a video based on bowler run-up.
    
    Args:
        video_path (str): Path to the video file.
        model_path (str): Path to the saved Keras model holding the run-up detector.
        fps_to_sample (int): How many frames per second to actually pass to the CNN to save compute.
        threshold (float): Confidence threshold for the binary classifier.
        
    Returns:
        list: A list of timestamps (in seconds) indicating the start of a recognized delivery run-up.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file {model_path} not found.")

    print(f"Vision Module: Loading CNN model from {model_path}...")
    model = tf.keras.models.load_model(model_path)
    
    print(f"Vision Module: Processing video {video_path}...")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
        
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps == 0 or np.isnan(video_fps):
        video_fps = 30.0 # fallback approximation
        
    # How many actual video frames to skip between predictions
    frame_interval = int(video_fps / fps_to_sample) if video_fps > fps_to_sample else 1
    
    delivery_times = []
    in_runup = False
    
    frame_count = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Vision Module: Total frames in video: {total_frames} @ {video_fps} FPS. Sampling every {frame_interval} frames.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count % frame_interval == 0:
            current_sec = frame_count / video_fps
            
            # Preprocess the frame
            # cv2 read as BGR, model trained on MobileNetV2 uses RGB, normalized to [0,1]
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (224, 224))
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_batch = np.expand_dims(img_array, axis=0) # Shape: (1, 224, 224, 3)
            
            # Predict
            pred = model.predict(img_batch, verbose=0)[0][0]
            
            if pred >= threshold:
                if not in_runup:
                    in_runup = True
                    delivery_times.append(current_sec)
                    print(f"Vision Module: Run-up detected at {current_sec:.1f}s")
            else:
                in_runup = False
                
        frame_count += 1
        
    cap.release()
    print(f"Vision Module: Detected {len(delivery_times)} deliveries in total.")
    
    return delivery_times

def detect_runup_in_window(video_path, model_path='cricket_runup_final.h5', start_time=0.0, end_time=10.0, fps_to_sample=2, threshold=0.5):
    """
    Scans a specific window of a video to find the exact start time of a bowler run-up.
    Returns the timestamp of the first frame that exceeds the threshold, or None if no run-up is found.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file {model_path} not found.")

    print(f"Vision Module: Starting targeted CNN scan from {start_time:.1f}s to {end_time:.1f}s...")
    model = tf.keras.models.load_model(model_path)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
        
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps == 0 or np.isnan(video_fps):
        video_fps = 30.0
        
    frame_interval = int(video_fps / fps_to_sample) if video_fps > fps_to_sample else 1
    
    start_frame = int(max(0, start_time) * video_fps)
    end_frame = int(end_time * video_fps)
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    current_frame_count = start_frame
    
    found_time = None
    
    while current_frame_count <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break
            
        if current_frame_count % frame_interval == 0:
            current_sec = current_frame_count / video_fps
            
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (224, 224))
            img_array = np.array(img, dtype=np.float32) / 255.0
            img_batch = np.expand_dims(img_array, axis=0) 
            
            pred = model.predict(img_batch, verbose=0)[0][0]
            
            if pred >= threshold:
                found_time = current_sec
                print(f"Vision Module: Targeted run-up pinpointed at {current_sec:.1f}s!")
                break
                
        current_frame_count += 1
        
    cap.release()
    return found_time

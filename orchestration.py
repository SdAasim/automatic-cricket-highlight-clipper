import os
import cv2
import numpy as np
from moviepy import VideoFileClip, concatenate_videoclips

from modules.vision_module import detect_runup_in_window
from modules.audio_module import get_audio_spikes
from modules.ocr_module import ScoreboardDetector

def main():
    VIDEO_INPUT = 'Cricket_match.mp4'
    MODEL_PATH = 'cricket_runup_final.h5'
    OUTPUT_FILE = 'final_cricket_highlights.mp4'

    print("="*50)
    print("🏏 CRICKET HIGHLIGHT GENERATOR (OCR-FIRST) 🏏")
    print("="*50)

    if not os.path.exists(VIDEO_INPUT):
        print(f"Warning: Please ensure '{VIDEO_INPUT}' is in the current directory!")
        return

    # STEP 1: Process Audio (The Excitement Filter)
    print("\n--- STEP 1: AUDIO ANALYSIS ---")
    spike_times = get_audio_spikes(VIDEO_INPUT, distance_sec=10, threshold_multiplier=3.0)
    if not spike_times:
        print("No audio spikes detected. Exiting.")
        return

    # STEP 2: OCR Tracking (Find Delivered Balls)
    print("\n--- STEP 2: OCR OVERS TRACKING ---")
    detector = ScoreboardDetector(gpu=True)
    
    cap = cv2.VideoCapture(VIDEO_INPUT)
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps == 0 or np.isnan(video_fps):
        video_fps = 30.0
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # We calibrate on the first valid frame
    ret, initial_frame = cap.read()
    if not ret or not detector.calibrate(initial_frame):
        print("Warning: Could not calibrate OCR on the very first frame. Will try to re-calibrate automatically.")
    
    # Scan OCR every 3 seconds to be extremely fast and detect Over changes
    ocr_interval_sec = 3
    frame_interval = int(video_fps * ocr_interval_sec)
    
    ball_timestamps = []
    last_seen_over = -1.0
    
    frame_count = 0
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    while frame_count < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count)
        ret, frame = cap.read()
        if not ret:
            break
            
        current_sec = frame_count / video_fps
        
        # Recalibrate if lost
        if not detector.roi:
            detector.calibrate(frame)
            
        overs_val = detector.read_overs(frame)
        if overs_val is not None:
            if last_seen_over != -1.0 and overs_val > last_seen_over:
                print(f"OCR Tracking: Over incremented `{last_seen_over}` -> `{overs_val}` at {current_sec:.1f}s. Ball completed!")
                ball_timestamps.append(current_sec)
            last_seen_over = overs_val
                
        # Jump directly to the next interval
        frame_count += frame_interval
        
    cap.release()
    print(f"Detected {len(ball_timestamps)} total deliveries via continuous OCR tracking.")

    # STEP 3: Intersection & Filtering
    print("\n--- STEP 3: AUDIO EXCITATION FILTERING ---")
    confirmed_highlights = []
    
    for b_time in ball_timestamps:
        # A ball is completed at b_time. Action happens roughly within [b_time - 25, b_time] seconds.
        # Let's see if an audio spike overlaps with this window or slightly after it.
        for s_time in spike_times:
            if -30 <= (s_time - b_time) <= 10:
                confirmed_highlights.append(b_time)
                break
                
    print(f"Filtered down to {len(confirmed_highlights)} exciting deliveries.")
    
    if not confirmed_highlights:
        print("No exciting deliveries found. Exiting.")
        return

    # STEP 4: Pinpointing Run-up with CNN
    print("\n--- STEP 4: PINPOINTING RUN-UP (TARGETED CNN) ---")
    perfect_clips_starts = []
    
    for idx, b_time in enumerate(confirmed_highlights):
        print(f"\nTargeting CNN for Highight {idx+1} (Ball ending near {b_time:.1f}s)...")
        # Run-up starts around 15-25 seconds before the over graphic updates
        scan_start = max(0, b_time - 25)
        scan_end = b_time
        
        # Wake up the heavy CNN specifically for this tiny slice
        runup_start = detect_runup_in_window(
            video_path=VIDEO_INPUT,
            model_path=MODEL_PATH,
            start_time=scan_start,
            end_time=scan_end,
            fps_to_sample=2,
            threshold=0.5
        )
        
        if runup_start is not None:
            perfect_clips_starts.append((runup_start, b_time))
        else:
            print(f"Warning: CNN couldn't find run-up in the expected window. Utilizing math fallback.")
            perfect_clips_starts.append((scan_start + 5, b_time)) # Rough estimate backup

    # STEP 5: Intelligent Clipping
    print("\n--- STEP 5: CLIPPING & STITCHING ---")
    video = VideoFileClip(VIDEO_INPUT)
    clips = []
    
    for i, (clip_start, clip_end) in enumerate(perfect_clips_starts):
        t_start = max(0, clip_start - 2) # Lead in 2s before the exact true run-up
        t_end = min(video.duration, clip_end + 3) # Show play settling and graphic updating
        
        print(f"Creating Final Clip {i+1}: {t_start:.1f}s to {t_end:.1f}s")
        clip = video.subclipped(t_start, t_end)
        clips.append(clip)
        
    if clips:
        print("\nStitching final video together...")
        final_highlights = concatenate_videoclips(clips)
        final_highlights.write_videofile(OUTPUT_FILE, codec="libx264", audio_codec="aac")
        print(f"\n✅ SUCCESS: '{OUTPUT_FILE}' has been generated using OCR-First Pipeline!")

if __name__ == "__main__":
    main()

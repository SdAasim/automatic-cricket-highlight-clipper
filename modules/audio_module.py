import librosa
import numpy as np
from scipy.signal import find_peaks
from moviepy import VideoFileClip
import os

def get_audio_spikes(video_path, distance_sec=10, threshold_multiplier=3.0):
    """
    Extracts audio from a video file and identifies timestamps with loud energy spikes.
    
    Args:
        video_path (str): Path to the video file.
        distance_sec (int): Minimum distance between spikes in seconds.
        threshold_multiplier (float): Multiplier for the standard deviation to set the threshold.
        
    Returns:
        list: A list of timestamps (in seconds) indicating when audio spikes occurred.
    """
    print("Audio Module: Extracting audio stream from video...")
    video = VideoFileClip(video_path)
    
    # We extract the audio to a temporary wav file that librosa CAN read
    temp_audio = "temp_audio_module.wav"
    video.audio.write_audiofile(temp_audio, codec='pcm_s16le', logger=None)
    
    # Now load that temp file with librosa
    y, sr = librosa.load(temp_audio, sr=22050)
    os.remove(temp_audio) # Clean up the temp file
    
    print("Audio Module: Analyzing audio energy for sudden spikes...")
    rms = librosa.feature.rms(y=y)[0]
    rms_smoothed = np.convolve(rms, np.ones(25)/25, mode='same')
    
    # Calculate the rate of change (first derivative) to find SUDDEN spikes
    rms_diff = np.diff(rms_smoothed, prepend=rms_smoothed[0])
    
    # Dynamic threshold based on the rate of change
    diff_threshold = np.mean(rms_diff) + (np.std(rms_diff) * threshold_multiplier)
    
    # We still want the overall volume to be above average (to avoid counting sudden quiet noises)
    min_volume_threshold = np.mean(rms_smoothed)
    
    # Find peaks in the rate of change
    distance_frames = int((22050 // 512) * distance_sec)
    peaks, _ = find_peaks(rms_diff, height=diff_threshold, distance=distance_frames)
    
    # Filter peaks to ensure the absolute volume is also sufficient
    valid_peaks = [p for p in peaks if rms_smoothed[p] > min_volume_threshold]
    
    highlight_times = librosa.frames_to_time(valid_peaks, sr=sr)
    spikes_list = highlight_times.tolist()
    
    print(f"Audio Module: Detected {len(spikes_list)} potential excitement spikes.")
    return spikes_list

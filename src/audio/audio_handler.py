import os
import wave
import time
import numpy as np
import pyaudio
from typing import List, Optional, Tuple

from ..utils.config import (
    CHUNK, FORMAT, CHANNELS, RATE, SILENCE_THRESHOLD,
    SILENCE_DURATION
)

def is_silence(audio_chunk: bytes) -> bool:
    """
    Determines if an audio chunk contains silence based on amplitude threshold.
    
    Args:
        audio_chunk (bytes): Raw audio data to analyze
        
    Returns:
        bool: True if the audio chunk is considered silence, False otherwise
    """
    try:
        data = np.frombuffer(audio_chunk, dtype=np.int16)
        amplitude = np.max(np.abs(data))
        return amplitude < SILENCE_THRESHOLD
    except Exception as e:
        print(f"Error checking silence: {e}")
        return True

def get_input_devices() -> Tuple[List[int], Optional[int]]:
    """
    Lists all available input devices and identifies the default device.
    
    Returns:
        Tuple[List[int], Optional[int]]: List of input device indices and the default input device index
    """
    p = pyaudio.PyAudio()
    input_devices = []
    default_input = None
    
    try:
        for i in range(p.get_device_count()):
            dev_info = p.get_device_info_by_index(i)
            if dev_info['maxInputChannels'] > 0:
                input_devices.append(i)
                print(f"Device {i}: {dev_info['name']}")
                if dev_info.get('isDefaultInputDevice', False):
                    default_input = i
                    print(f"  (Default Input Device)")
    finally:
        p.terminate()
        
    return input_devices, default_input

def record_audio(device_index: Optional[int] = None) -> bytes:
    """
    Records audio from the specified input device until silence is detected.
    
    Features:
    - Tests audio input before recording
    - Monitors audio levels for speech detection
    - Stops recording after detecting silence for a specified duration
    - Has a maximum recording duration safety limit
    
    Args:
        device_index (int, optional): Index of the audio input device to use
        
    Returns:
        bytes: Raw audio data recorded, or empty bytes if recording failed
    """
    p = pyaudio.PyAudio()
    
    try:
        # Basic device info
        print(f"\nUsing device index: {device_index}")
        if device_index is not None:
            dev_info = p.get_device_info_by_index(device_index)
            print(f"Device: {dev_info['name']}")
        
        stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            frames_per_buffer=CHUNK,
            input_device_index=device_index
        )
        
        # Test the audio stream
        print("\nTesting audio input - please speak...")
        test_frames = []
        for _ in range(10):
            data = stream.read(CHUNK, exception_on_overflow=False)
            amplitude = np.max(np.abs(np.frombuffer(data, dtype=np.int16)))
            if amplitude > SILENCE_THRESHOLD:
                test_frames.append(True)
            else:
                test_frames.append(False)
        
        if any(test_frames):
            print("Audio input confirmed working!")
        else:
            print("Warning: No significant audio detected during test!")
            print(f"Current SILENCE_THRESHOLD: {SILENCE_THRESHOLD}")
        
        print("\nListening... (speak your message)")
        frames = []
        silence_frames = 0
        required_silence_frames = int(SILENCE_DURATION * RATE / CHUNK)
        has_speech = False
        
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            frames.append(data)
            amplitude = np.max(np.abs(np.frombuffer(data, dtype=np.int16)))
            
            if amplitude > SILENCE_THRESHOLD:
                print(".", end="", flush=True)
                has_speech = True
                silence_frames = 0
            else:
                if has_speech:  # Only count silence after we've detected speech
                    silence_frames += 1
                    if silence_frames >= required_silence_frames:
                        print("\nSilence detected, stopping recording...")
                        break
            
            # Safety check - stop if recording gets too long (30 seconds)
            if len(frames) > int(30 * RATE / CHUNK):
                print("\nMaximum recording duration reached")
                break
        
        if len(frames) > 0:
            print("\nFinished recording")
            return b''.join(frames)
        else:
            print("\nNo audio recorded")
            return b''
        
    except Exception as e:
        print(f"Error in recording: {e}")
        return b''
        
    finally:
        try:
            stream.stop_stream()
            stream.close()
        except Exception:
            pass
        p.terminate()

def play_audio(wav_file_path: str) -> None:
    """
    Plays a WAV audio file through the system's default output device.
    
    Features:
    - Verifies file existence
    - Handles audio stream setup and cleanup
    - Plays audio in chunks for memory efficiency
    
    Args:
        wav_file_path (str): Path to the WAV file to play
    """
    try:
        if not os.path.exists(wav_file_path):
            print(f"Audio file not found: {wav_file_path}")
            return
            
        # Ensure the file is completely written
        time.sleep(0.1)
        
        try:
            wf = wave.open(wav_file_path, 'rb')
        except Exception as e:
            print(f"Error opening WAV file: {e}")
            return
            
        p = pyaudio.PyAudio()
        
        try:
            # Open stream
            stream = p.open(
                format=p.get_format_from_width(wf.getsampwidth()),
                channels=wf.getnchannels(),
                rate=wf.getframerate(),
                output=True
            )
            
            # Read data in chunks
            data = wf.readframes(CHUNK)
            
            print("Playing audio response...")
            while len(data) > 0:
                stream.write(data)
                data = wf.readframes(CHUNK)
                
        finally:
            # Cleanup
            stream.stop_stream()
            stream.close()
            p.terminate()
            wf.close()
        
    except Exception as e:
        print(f"Error playing audio: {e}")
        import traceback
        traceback.print_exc() 
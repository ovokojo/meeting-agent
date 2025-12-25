import re
import wave
import os
from typing import Optional

from openai import OpenAI
from ..utils.config import CHANNELS, RATE, TEMP_WAV_FILE, OPENAI_API_KEY

client = OpenAI(api_key=OPENAI_API_KEY)

def create_wake_phrase_regex(wake_phrase: str) -> re.Pattern:
    """
    Creates a flexible regular expression pattern to match a wake phrase in text.
    
    The pattern allows for optional punctuation and whitespace between words, making it
    more robust for real-world speech recognition scenarios.
    
    Args:
        wake_phrase (str): The wake phrase to create a pattern for (e.g., "meeting agent")
        
    Returns:
        re.Pattern: A compiled regex pattern that matches the wake phrase with flexible spacing
    """
    # Escape any special regex characters in the wake phrase
    escaped_phrase = re.escape(wake_phrase)
    # Split the escaped phrase into words and join with flexible whitespace/punctuation pattern
    words = escaped_phrase.split(r'\ ')
    pattern = r'\b' + r'\b[,\s]*\b'.join(words) + r'\b'
    return re.compile(pattern, re.IGNORECASE)

def extract_question(transcribed_text: str, wake_phrase_regex: re.Pattern) -> str:
    """
    Extracts the question or command that follows the wake phrase in transcribed text.
    
    Args:
        transcribed_text (str): The full transcribed text to search in
        wake_phrase_regex (re.Pattern): The compiled regex pattern for the wake phrase
        
    Returns:
        str: The extracted question/command after the wake phrase, or empty string if no wake phrase found
    """
    match = wake_phrase_regex.search(transcribed_text)
    if match:
        # Get everything after the matched wake phrase and strip extra punctuation/spaces
        question = transcribed_text[match.end():].strip(" ,.:;!?")
        return question
    return ""

def process_audio(audio_data: bytes) -> str:
    """
    Processes recorded audio data using OpenAI's Whisper model for speech-to-text transcription.
    
    The function:
    - Saves audio data to a temporary WAV file
    - Sends it to Whisper API for transcription
    - Cleans up temporary files
    
    Args:
        audio_data (bytes): Raw audio data to transcribe
        
    Returns:
        str: Transcribed text, or empty string if processing failed
    """
    if not audio_data:
        return ""
        
    try:
        # Save the audio data to a temporary WAV file
        with wave.open(TEMP_WAV_FILE, 'wb') as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)  # 2 bytes for int16
            wf.setframerate(RATE)
            wf.writeframes(audio_data)
        
        print("\nTranscribing audio with Whisper...")
        
        # Open and send the WAV file
        with open(TEMP_WAV_FILE, 'rb') as audio_file:
            response = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                response_format="text"
            )
        
        # Clean up temporary file
        try:
            os.remove(TEMP_WAV_FILE)
        except Exception as e:
            print(f"Error cleaning up temporary file: {e}")
        
        print(f"\nTranscribed text: {response}")
        return response
        
    except Exception as e:
        print(f"Error processing audio: {e}")
        return "" 
import os
import time
from typing import Tuple, Optional

from openai import OpenAI
from pydub import AudioSegment

from ..utils.config import (
    OPENAI_API_KEY, system_context,
    RESPONSE_WAV_FILE, TEMP_MP3_FILE
)

client = OpenAI(api_key=OPENAI_API_KEY)

def generate_response(prompt_text: str) -> Tuple[str, Optional[str]]:
    """
    Generates both text and audio responses using OpenAI's GPT-4 and TTS services.
    
    The function:
    - Generates text response using GPT-4
    - Converts text to speech using OpenAI's TTS
    - Handles audio format conversion from MP3 to WAV
    
    Args:
        prompt_text (str): The user's question or command
        
    Returns:
        tuple: (text_response: str, wav_file_path: str or None)
            - text_response: The generated text response
            - wav_file_path: Path to the generated audio file, or None if audio generation failed
    """
    try:
        # First get the text response
        completion = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_context},
                {"role": "user", "content": prompt_text}
            ]
        )
        
        text_response = completion.choices[0].message.content
        
        # Generate speech and save to a temporary MP3 file
        response = client.audio.speech.create(
            model="tts-1",
            voice="alloy",
            input=text_response
        )
        
        # Save the MP3 response
        with open(TEMP_MP3_FILE, "wb") as file:
            response_bytes = b''
            for chunk in response.iter_bytes():
                response_bytes += chunk
            file.write(response_bytes)
            file.flush()
            os.fsync(file.fileno())
        
        # Small delay to ensure file is written
        time.sleep(0.1)
        
        # Convert MP3 to WAV using pydub
        try:
            audio = AudioSegment.from_mp3(TEMP_MP3_FILE)
            audio.export(RESPONSE_WAV_FILE, format="wav")
            
            # Clean up temporary MP3 file
            os.remove(TEMP_MP3_FILE)
            
            return text_response, RESPONSE_WAV_FILE
            
        except Exception as e:
            print(f"Error converting audio format: {e}")
            if os.path.exists(TEMP_MP3_FILE):
                os.remove(TEMP_MP3_FILE)
            return text_response, None
        
    except Exception as e:
        print(f"Error generating response: {e}")
        return "Sorry, I had an error generating a response.", None 
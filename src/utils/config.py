import os
import pyaudio
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DEFAULT_SYSTEM_CONTEXT = "You are a helpful assistant"
DEFAULT_WAKE_PHRASE = "meeting agent"

# Load customizable settings from environment
system_context = os.getenv("SYSTEM_CONTEXT", DEFAULT_SYSTEM_CONTEXT)
default_wake_phrase = os.getenv("WAKE_PHRASE", DEFAULT_WAKE_PHRASE)

# Audio Configuration
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
SILENCE_THRESHOLD = 500
SILENCE_DURATION = 1.0

# File paths
TEMP_WAV_FILE = "temp_input.wav"
RESPONSE_WAV_FILE = "response.wav"
TEMP_MP3_FILE = "temp_response.mp3" 
# Meeting Agent

A simple voice-interactive agent that listens for a customizable wake phrase, transcribes speech using OpenAI's Whisper API, generates responses using GPT-4, and speaks back using OpenAI's Text-to-Speech.

## Features

- Customizable wake phrase (set at launch)
- Real-time audio streaming and speech detection
- **Speech-to-text transcription using Whisper-1**
- **Text response generation using GPT-4**
- **Text-to-speech using OpenAI TTS-1**
- Audio input device selection with auto-detection
- Silence-based recording with configurable thresholds
- Configurable audio parameters and system context
- Dual entry points: monolithic (`agent.py`) and modular (`src/main.py`) versions

## Prerequisites

- Python 3.11 (required by the run script)
- An OpenAI API key with access to GPT-4, Whisper, and TTS
- A working microphone
- Speakers or headphones for audio output

## Project Structure

```
meeting-agent/
├── agent.py                    # Monolithic version (all-in-one)
├── src/
│   ├── main.py                # Modular version entry point
│   ├── audio/
│   │   └── audio_handler.py   # Audio recording and playback
│   ├── text/
│   │   └── text_processor.py  # Wake phrase detection and transcription
│   ├── response/
│   │   └── response_generator.py  # GPT-4 and TTS generation
│   └── utils/
│       └── config.py         # Configuration management
├── requirements.txt
├── run.sh                     # Quick setup script (macOS/Linux)
└── .env                       # Environment variables (create this)
```

The project offers two versions:
- **`agent.py`**: All-in-one monolithic script with all functionality in a single file
- **`src/main.py`**: Modular version with separated concerns in dedicated modules

## Express Setup (macOS/Linux)

For a quicker setup on macOS or Linux systems, you can use the provided shell script:

1. Make the script executable:
```bash
chmod +x run.sh
```

2. Run the script:
```bash
./run.sh
```

This script will:
- Create a new virtual environment with Python 3.11
- Activate the virtual environment
- Install all required packages
- Start the application using the monolithic version (`agent.py`)

## Step-by-Step Installation

1. Install system dependencies:

```bash
# On macOS
brew install portaudio ffmpeg

# On Ubuntu/Linux
sudo apt-get install python3-pyaudio portaudio19-dev ffmpeg
```

2. Create and activate a virtual environment:

```bash
# On Windows
python3.11 -m venv venv
.\venv\Scripts\activate

# On macOS/Linux
python3.11 -m venv venv
source venv/bin/activate
```

3. Install the required packages:

```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the project root directory:

```
OPENAI_API_KEY=your_api_key_here
SYSTEM_CONTEXT=your_custom_system_prompt_here
WAKE_PHRASE=your_custom_wake_phrase_here
```

Replace:
- `your_api_key_here` with your actual OpenAI API key
- `your_custom_system_prompt_here` with your desired system context (defaults to "You are a helpful assistant" if not set)
- `your_custom_wake_phrase_here` with your desired wake phrase (defaults to "meeting agent" if not set)

## Audio Setup

The script will automatically list available input devices when started. You may need to configure your system's default audio input/output devices or modify the script to use specific device indices.

### PyAudio Installation Notes

- On Windows: PyAudio should install directly through pip
- On macOS: You may need to install PortAudio and FFmpeg first:
  ```bash
  brew install portaudio ffmpeg
  ```
- On Linux: Install PortAudio development package first:
  ```bash
  sudo apt-get install python3-dev portaudio19-dev
  ```

## Usage

### Running the Application

You have two options for running the application:

**Option 1: Monolithic version (agent.py)**
```bash
python agent.py
```

**Option 2: Modular version (src/main.py)**
```bash
python src/main.py
```

### Using the Assistant

1. Ensure your virtual environment is activated
2. Run the application using either option above
3. The script will display available audio input devices
4. Enter your preferred device number (or press Enter for default)
5. Enter your preferred wake phrase (or press Enter to use the default "meeting agent")
6. When the assistant is listening, say your wake phrase followed by your question
   - Example: "meeting agent, what's the weather like today?"
7. The assistant will:
   - Transcribe your speech using Whisper
   - Generate a text response using GPT-4
   - Convert the response to speech and play it
8. The loop continues until you press Ctrl+C to exit

### How It Works

1. **Audio Recording**: Records audio until 1 second of silence is detected (max 30 seconds)
2. **Transcription**: Uses Whisper-1 to convert speech to text
3. **Wake Phrase Detection**: Regex-based detection of the wake phrase
4. **Response Generation**: GPT-4 generates a contextual response
5. **Audio Playback**: Converts response to speech using TTS-1 and plays it

## Configuration

### Environment Variables (.env)

Create a `.env` file in the project root with the following options:

```
OPENAI_API_KEY=your_api_key_here
SYSTEM_CONTEXT=your_custom_system_prompt_here
WAKE_PHRASE=your_custom_wake_phrase_here
```

**Environment Variables:**
- `OPENAI_API_KEY` (required): Your OpenAI API key
- `SYSTEM_CONTEXT` (optional): The AI's persona and behavior (default: "You are a helpful assistant")
- `WAKE_PHRASE` (optional): Custom wake phrase (default: "meeting agent")

### Audio Configuration (config.py)

You can modify these values in `src/utils/config.py`:

- `CHUNK = 1024`: Audio chunk size for streaming
- `FORMAT = pyaudio.paInt16`: Audio format (16-bit PCM)
- `CHANNELS = 1`: Mono audio
- `RATE = 16000`: Sample rate (16kHz, optimized for Whisper)
- `SILENCE_THRESHOLD = 500`: Amplitude threshold for silence detection (adjust based on your microphone)
- `SILENCE_DURATION = 1.0`: Seconds of silence to stop recording

## Troubleshooting

1. **No audio input detected:**
   - Check if your microphone is properly connected
   - Verify the correct input device is selected
   - Adjust the `THRESHOLD` value based on your microphone sensitivity

2. **PyAudio installation issues:**
   - Make sure you have the appropriate audio development libraries installed for your OS
   - On Windows, try using a precompiled wheel if pip installation fails

3. **API errors:**
   - Verify your OpenAI API key is correctly set in the `.env` file
   - Check your internet connection
   - Ensure you have sufficient API credits

4. **Audio playback issues:**
   - Ensure speakers are properly configured
   - Verify file permissions for writing WAV files
   - Check if generated WAV files contain audio (try playing manually)

5. **OpenAI API issues:**
   - Verify your account has access to:
     - `whisper-1` (speech-to-text)
     - `gpt-4` or `gpt-4-turbo` (text generation)
     - `tts-1` (text-to-speech)
   - Check your API quota limits
   - Ensure you're using OpenAI Python package v1.12+
   - Verify all models are available in your region

## Architecture Details

### Modular Version (Recommended)

The modular version separates concerns into distinct modules:

- **`audio_handler.py`**: Handles all audio operations
  - `get_input_devices()`: Lists available microphones
  - `record_audio()`: Records until silence detected
  - `play_audio()`: Plays WAV audio files
  - `is_silence()`: Detects silence in audio chunks

- **`text_processor.py`**: Manages transcription and wake phrase detection
  - `process_audio()`: Transcribes audio using Whisper
  - `create_wake_phrase_regex()`: Creates flexible wake phrase patterns
  - `extract_question()`: Extracts questions after wake phrase

- **`response_generator.py`**: Generates AI responses
  - `generate_response()`: Creates text and audio using GPT-4 and TTS

- **`config.py`**: Centralized configuration management

### Monolithic Version (Legacy)

The `agent.py` file contains all functionality in a single script, useful for quick testing or understanding the complete flow.

### Audio Processing Pipeline

1. **Recording**: 16kHz, 16-bit PCM, mono (optimized for Whisper)
2. **Silence Detection**: Amplitude-based with configurable threshold
3. **Transcription**: OpenAI Whisper API (whisper-1 model)
4. **Wake Phrase**: Regex pattern matching with flexible spacing/punctuation
5. **Text Generation**: GPT-4 chat completions
6. **Speech Synthesis**: OpenAI TTS (tts-1 model, alloy voice)
7. **Format Conversion**: MP3 → WAV using pydub

### Wake Phrase Flexibility

The wake phrase detection uses regex patterns that allow for:
- Optional punctuation between words
- Variable whitespace
- Case-insensitive matching

Examples for wake phrase "meeting agent":
- "meeting agent, tell me the time" ✓
- "meeting agent what is the weather" ✓
- "meeting-agent tell me a joke" ✓

## Contributing

Contributions are welcome! The modular structure makes it easy to:
- Add new speech-to-text or text-to-speech providers
- Implement conversation history/context management
- Add custom audio processing features
- Enhance wake phrase detection algorithms

## License

MIT License

Copyright (c) 2024

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
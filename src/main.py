from .audio.audio_handler import get_input_devices, record_audio, play_audio
from .text.text_processor import create_wake_phrase_regex, extract_question, process_audio
from .response.response_generator import generate_response
from .utils.config import default_wake_phrase
import os

def main():
    """
    Main function that runs the voice assistant application.
    
    Features:
    - Lists and allows selection of audio input devices
    - Configures wake phrase
    - Runs continuous loop for:
        - Recording audio
        - Processing speech to text
        - Detecting wake phrase
        - Generating and playing responses
    - Handles graceful shutdown
    """
    # Get available input devices
    input_devices, default_input = get_input_devices()
    
    if not input_devices:
        print("Error: No input devices found!")
        return

    # If no default was found, use the first available input device
    if default_input is None and input_devices:
        default_input = input_devices[0]
        print(f"\nNo default device found, using first available device: {default_input}")
    
    print(f"\nDefault input device index: {default_input}")
    
    # Let user select input device
    device_selection = input("\nEnter the device number to use (press Enter for default): ").strip()
    device_index = int(device_selection) if device_selection else default_input
    
    if device_index not in input_devices:
        print(f"Warning: Selected device {device_index} not in available input devices. Using default.")
        device_index = default_input
    
    # Let user set wake phrase with proper default handling
    wake_phrase = input(f"\nEnter the wake phrase you want to use (press Enter for default '{default_wake_phrase}'): ").strip()
    wake_phrase = default_wake_phrase if not wake_phrase else wake_phrase
    wake_phrase_regex = create_wake_phrase_regex(wake_phrase)
    
    print(f"\nUsing device {device_index}")
    print(f"Assistant is ready! Say '{wake_phrase}' followed by your question.")
    print("(Recording will stop after 1 second of silence)")
    
    try:
        while True:
            # Record audio until silence
            audio_data = record_audio(device_index)
            if len(audio_data) > 0:
                print("\nAudio captured, processing...")
                # Process the audio
                text = process_audio(audio_data)
                
                if text:
                    question = extract_question(text, wake_phrase_regex)
                    if question:
                        print(f"\nWake word detected! Question: {question}")
                        response_text, audio_file = generate_response(question)
                        print(f"\nAssistant response: {response_text}")
                        
                        if audio_file:
                            print(f"\nPlaying audio response...")
                            play_audio(audio_file)
                            try:
                                os.remove(audio_file)
                            except Exception as e:
                                print(f"Error cleaning up audio file: {e}")
                    else:
                        print("No wake word detected in transcription.")
                
    except KeyboardInterrupt:
        print("\nStopping the assistant...")

if __name__ == "__main__":
    main() 
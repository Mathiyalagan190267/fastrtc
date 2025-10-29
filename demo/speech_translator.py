"""
Demo: Real-time Speech Translator using FastRTC + Whisper + OpenAI TTS.

- Streams your microphone input via WebRTC.
- Transcribes speech in real-time using Whisper.
- Translates the text using OpenAI GPT.
- Speaks the translation back using OpenAI TTS.
"""

from fastrtc import Stream
from openai import OpenAI

client = OpenAI()

def translate_audio(data):
    """
    Handles incoming audio frames:
    1. Transcribe to text (Whisper)
    2. Translate using GPT
    3. Speak using TTS
    """
    # Step 1: Transcribe
    transcript = client.audio.transcriptions.create(
        model="gpt-4o-mini-transcribe",
        file=data.audio
    ).text

    # Step 2: Translate to English
    translation = client.responses.create(
        model="gpt-4o-mini",
        input=f"Translate this to English:\n{transcript}"
    ).output[0].content[0].text

    # Step 3: Text-to-speech output
    audio_output = client.audio.speech.create(
        model="gpt-4o-mini-tts",
        voice="alloy",
        input=translation
    )
    return audio_output

# Create the FastRTC stream
stream = Stream(translate_audio, vad=True)

if __name__ == "__main__":
    # Launch the demo UI
    stream.ui.launch(title="🎙️ Real-time Speech Translator")

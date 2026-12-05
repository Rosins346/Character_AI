import asyncio
import io
import math
import os
import time
import wave
import cv2
import numpy as np
import sounddevice as sd
import speech_recognition as sr
from google import genai
from google.genai import types

api_key = os.environ.get("GEMINI API KEY HERE", "[GEMINI API KEY HERE]")


# --- Audio & Model Configuration ---
CHANNELS = 1
SEND_RATE = 16000   # 16 kHz mic input
RECV_RATE = 24000   # 24 kHz speaker output
CHUNK = 1024
MODEL = "gemini-3.8-live"

# --- Shared Character State ---
character_state = {
    "emotion": "neutral",   # neutral, happy, surprised, thinking, wave
    "mouth_open": 0.0,      # 0.0 (closed) to 1.0 (wide open)
}

# Tool so Gemini can control the character's acting
SET_EXPRESSION_TOOL = {
    "function_declarations": [
        {
            "name": "set_expression",
            "description": "Change your character's facial expression or pose to match your reaction to what you see or hear.",
            "parameters": {
                "type": "object",
                "properties": {
                    "emotion": {
                        "type": "string",
                        "enum": [
                            "neutral", "happy", "surprised", "thinking", "wave",
                            "angry", "sad", "love", "confused", "laughing"
                        ],
                        "description": "The expression or action to perform.",
                    }
                },
                "required": ["emotion"],
            },
        }
    ]
}

CONFIG = {
    "response_modalities": ["AUDIO"],
    "tools": [SET_EXPRESSION_TOOL],
    "system_instruction": (
        "You are a kind and helpful AI character assistant. You can express emotions and perform actions based on the conversation. BE VERY EXPRESSIVE AND USE THE set_expression TOOL TO SHOW EMOTIONS on EVERY REPLY  "
    ),
}

audio_out_queue = asyncio.Queue()
recognizer = sr.Recognizer()


# --- 1. Stream Microphone Audio to Gemini ---
def listen_and_transcribe_phrase():
    """Listens until you pause speaking, then returns the transcribed text string."""
    block_size = 1024
    silence_threshold = 450      # Raise if background noise triggers it
    max_silence_blocks = 22      # ~1.4 seconds of silence ends your sentence
    frames = []
    speaking = False
    silent_blocks = 0

    with sd.RawInputStream(
        samplerate=SEND_RATE, channels=CHANNELS, dtype="int16", blocksize=block_size
    ) as stream:
        while True:
            raw_bytes, _ = stream.read(block_size)
            data = bytes(raw_bytes)
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
            volume = np.sqrt(np.mean(samples ** 2)) if len(samples) > 0 else 0.0

            if volume > silence_threshold:
                speaking = True
                silent_blocks = 0
                frames.append(data)
            elif speaking:
                frames.append(data)
                silent_blocks += 1
                if silent_blocks >= max_silence_blocks:
                    break

    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SEND_RATE)
        wf.writeframes(b"".join(frames))

    wav_buffer.seek(0)
    with sr.AudioFile(wav_buffer) as source:
        audio_data = recognizer.record(source)

    try:
        return recognizer.recognize_google(audio_data)
    except (sr.UnknownValueError, sr.RequestError):
        return ""




async def send_mic_audio(session):
    """Streams your live microphone audio directly to Gemini in real time."""
    mic_stream = sd.RawInputStream(
        samplerate=SEND_RATE, channels=CHANNELS, dtype="int16", blocksize=1024
    )
    mic_stream.start()
    try:
        while True:
            raw_bytes, _ = await asyncio.to_thread(mic_stream.read, 1024)
            await session.send_realtime_input(
                audio=types.Blob(data=bytes(raw_bytes), mime_type=f"audio/pcm;rate={SEND_RATE}")
            )
    finally:
        mic_stream.stop()
        mic_stream.close()

# --- 3. Receive Audio & Character Acting Commands from Gemini ---
async def receive_from_gemini(session):
    while True:
        async for msg in session.receive():
            if msg.tool_call:
                responses = []
                for fc in msg.tool_call.function_calls:
                    if fc.name == "set_expression":
                        new_emotion = fc.args.get("emotion", "neutral")
                        character_state["emotion"] = new_emotion
                        print(f"[Character Action] -> {new_emotion}")
                        responses.append(
                            types.FunctionResponse(
                                id=fc.id,
                                name=fc.name,
                                response={"status": "success", "emotion": new_emotion},
                            )
                        )
                if responses:
                    await session.send_tool_response(function_responses=responses)

            server_content = msg.server_content
            if not server_content:
                continue

            if server_content.interrupted:
                while not audio_out_queue.empty():
                    audio_out_queue.get_nowait()
                character_state["mouth_open"] = 0.0

            if server_content.model_turn:
                for part in server_content.model_turn.parts:
                    if part.inline_data and part.inline_data.data:
                        await audio_out_queue.put(part.inline_data.data)


# --- 4. Play Voice Audio & Drive Real-Time Lip Sync ---
async def play_speaker_audio():
    speaker_stream = sd.RawOutputStream(
        samplerate=RECV_RATE, channels=CHANNELS, dtype="int16"
    )
    speaker_stream.start()
    try:
        while True:
            audio_chunk = await audio_out_queue.get()
            samples = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32)
            rms = np.sqrt(np.mean(samples ** 2)) if len(samples) > 0 else 0.0
            character_state["mouth_open"] = min(1.0, rms / 4500.0)

            await asyncio.to_thread(speaker_stream.write, audio_chunk)

            if audio_out_queue.empty():
                character_state["mouth_open"] = 0.0
    finally:
        speaker_stream.stop()
        speaker_stream.close()


# --- 5. Render the Animated Character Window ---
async def render_character_window():
    window_name = "AI Character Assistant (Press Q to quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 500, 500)

    while True:
        t = time.time()
        emotion = character_state["emotion"]
        mouth = character_state["mouth_open"]

        # Background shifts slightly on strong moods
        bg_color = (35, 30, 55) if emotion == "angry" else (38, 32, 28)
        canvas = np.full((500, 500, 3), bg_color, dtype=np.uint8)

        # Idle breathing + fast bounce when laughing
        bounce = abs(math.sin(t * 14.0)) * 10 if emotion == "laughing" else 0
        bob_y = int(math.sin(t * 3.0) * 6 - bounce)
        cx, cy = 250, 260 + bob_y

        # Body & Head (slight reddish tint when angry)
        head_color = (170, 185, 250) if emotion == "angry" else (185, 215, 245)
        cv2.ellipse(canvas, (cx, cy + 170), (110, 90), 0, 180, 360, (210, 140, 70), -1)
        cv2.circle(canvas, (cx, cy), 115, head_color, -1)
        cv2.circle(canvas, (cx, cy), 115, (60, 60, 70), 3)

        # Waving Hand Action
        if emotion == "wave":
            wave_angle = math.sin(t * 10.0) * 25
            hand_x = int(cx + 150 + math.sin(t * 10.0) * 20)
            hand_y = int(cy + 10 + wave_angle * 0.4)
            cv2.line(canvas, (cx + 95, cy + 110), (hand_x, hand_y), head_color, 18)
            cv2.circle(canvas, (hand_x, hand_y), 24, head_color, -1)

        # Floating Hearts for "love"
        if emotion == "love":
            for i, offset_x in enumerate((-135, 135)):
                float_y = int(cy - 60 - ((t * 45 + i * 30) % 60))
                hx = cx + offset_x
                cv2.circle(canvas, (hx - 7, float_y), 8, (130, 90, 255), -1)
                cv2.circle(canvas, (hx + 7, float_y), 8, (130, 90, 255), -1)
                pts = np.array([[hx - 15, float_y + 3], [hx + 15, float_y + 3], [hx, float_y + 20]])
                cv2.fillPoly(canvas, [pts], (130, 90, 255))

        # Question Mark for "confused"
        if emotion == "confused":
            cv2.putText(
                canvas, "?", (cx + 125, cy - 65 + int(math.sin(t * 4) * 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, (120, 220, 255), 4
            )

        # Eyes
        blinking = (t % 4.0) < 0.14
        eye_y = cy - 20
        for side in (-42, 42):
            ex = cx + side
            if blinking:
                cv2.line(canvas, (ex - 18, eye_y), (ex + 18, eye_y), (40, 40, 50), 4)
            elif emotion in ("happy", "laughing"):
                cv2.ellipse(canvas, (ex, eye_y + 5), (18, 14), 0, 180, 360, (40, 40, 50), 4)
            elif emotion == "love":
                cv2.circle(canvas, (ex - 6, eye_y), 9, (110, 70, 255), -1)
                cv2.circle(canvas, (ex + 6, eye_y), 9, (110, 70, 255), -1)
                pts = np.array([[ex - 15, eye_y + 3], [ex + 15, eye_y + 3], [ex, eye_y + 20]])
                cv2.fillPoly(canvas, [pts], (110, 70, 255))
            elif emotion == "surprised":
                cv2.circle(canvas, (ex, eye_y), 20, (255, 255, 255), -1)
                cv2.circle(canvas, (ex, eye_y), 9, (40, 40, 50), -1)
            elif emotion == "sad":
                cv2.circle(canvas, (ex, eye_y + 4), 14, (40, 40, 50), -1)
                # Little blue tear drop
                tear_y = int(eye_y + 22 + (t * 25) % 18)
                cv2.circle(canvas, (ex + (10 if side > 0 else -10), tear_y), 5, (240, 180, 90), -1)
            else:
                cv2.circle(canvas, (ex, eye_y), 15, (40, 40, 50), -1)
                cv2.circle(canvas, (ex - 4, eye_y - 4), 5, (255, 255, 255), -1)

        # Eyebrows based on emotion
        if emotion == "angry":
            cv2.line(canvas, (cx - 62, eye_y - 34), (cx - 20, eye_y - 18), (40, 40, 50), 5)
            cv2.line(canvas, (cx + 20, eye_y - 18), (cx + 62, eye_y - 34), (40, 40, 50), 5)
        elif emotion == "sad":
            cv2.line(canvas, (cx - 62, eye_y - 18), (cx - 22, eye_y - 32), (50, 50, 60), 4)
            cv2.line(canvas, (cx + 22, eye_y - 32), (cx + 62, eye_y - 18), (50, 50, 60), 4)
        elif emotion == "confused":
            cv2.line(canvas, (cx - 60, eye_y - 36), (cx - 24, eye_y - 34), (50, 50, 60), 4)
            cv2.line(canvas, (cx + 24, eye_y - 22), (cx + 60, eye_y - 24), (50, 50, 60), 4)
        else:
            brow_offset = -10 if emotion == "surprised" else (6 if emotion == "thinking" else 0)
            cv2.line(canvas, (cx - 60, eye_y - 26 + brow_offset), (cx - 24, eye_y - 28), (50, 50, 60), 4)
            cv2.line(canvas, (cx + 24, eye_y - 28), (cx + 60, eye_y - 26 - brow_offset), (50, 50, 60), 4)

        # Lip-Synced & Emotion Mouth
        mouth_y = cy + 45
        mouth_h = int(4 + mouth * 34)
        if mouth > 0.08:
            cv2.ellipse(canvas, (cx, mouth_y), (28, mouth_h), 0, 0, 360, (55, 45, 160), -1)
            cv2.ellipse(canvas, (cx, mouth_y), (28, mouth_h), 0, 0, 360, (40, 40, 50), 3)
        elif emotion in ("happy", "love"):
            cv2.ellipse(canvas, (cx, mouth_y - 5), (28, 18), 0, 0, 180, (40, 40, 50), 4)
        elif emotion == "laughing":
            cv2.ellipse(canvas, (cx, mouth_y - 2), (30, 22), 0, 0, 180, (55, 45, 160), -1)
        elif emotion in ("sad", "angry"):
            cv2.ellipse(canvas, (cx, mouth_y + 14), (24, 14), 0, 180, 360, (40, 40, 50), 4)
        elif emotion == "confused":
            cv2.line(canvas, (cx - 20, mouth_y + 4), (cx + 20, mouth_y - 4), (40, 40, 50), 4)
        elif emotion == "surprised":
            cv2.circle(canvas, (cx, mouth_y + 4), 14, (55, 45, 160), -1)
        else:
            cv2.line(canvas, (cx - 22, mouth_y), (cx + 22, mouth_y), (40, 40, 50), 4)

        cv2.putText(
            canvas, f"Mood: {emotion.upper()}", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2
        )

        cv2.imshow(window_name, canvas)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            os._exit(0)
        await asyncio.sleep(0.03)

async def main():
    api_key = "[GEMINI API KEY HERE]"
    candidates = [
        ("v1beta", "gemini-3.8-live"),
        ("v1alpha", "gemini-3.8-live"),
        ("v1beta", "gemini-3.1-flash-live-preview"),
        ("v1alpha", "gemini-3.1-flash-live-preview"),
        ("v1beta", "gemini-2.5-flash-native-audio-preview-12-2025"),
        ("v1alpha", "gemini-2.5-flash-native-audio-preview-12-2025"),
    ]

    for api_ver, model_id in candidates:
        try:
            print(f"Trying {model_id} ({api_ver})...")
            client = genai.Client(api_key=api_key, http_options={"api_version": api_ver})
            async with client.aio.live.connect(model=model_id, config=CONFIG) as session:
                print(f"Connected with {model_id}! Put on headphones and say hello.")
                await asyncio.gather(
                    send_mic_audio(session),
                    #send_webcam_video(session),
                    receive_from_gemini(session),
                    play_speaker_audio(),
                    render_character_window(),
                )
                return
        except Exception as e:
            print(f"  -> Skipped ({e})")

    print("Could not connect to any Live model. Check your API key in Google AI Studio.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        cv2.destroyAllWindows()
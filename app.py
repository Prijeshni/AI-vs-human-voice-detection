from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import base64
import librosa
import numpy as np
import tempfile
import os

app = FastAPI(title="Human vs AI Voice Detection")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class AudioRequest(BaseModel):
    audio_base64: str

@app.get("/")
def home():
    return {"message": "Human vs AI Voice Detection API running"}

def analyze_audio(y, sr):
    pitches, _ = librosa.piptrack(y=y, sr=sr)
    pitch_values = pitches[pitches > 0]
    pitch_std = np.std(pitch_values) if len(pitch_values) > 0 else 0
    flatness = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    return pitch_std, flatness

@app.post("/detect")
def detect_voice(data: AudioRequest):
    temp_path = None
    try:
        # ✅ CLEAN BASE64 (handles Swagger / newline issues)
        clean_base64 = "".join(data.audio_base64.split())

        if len(clean_base64) < 1000:
            return {"error": "Audio data too short or invalid"}

        audio_bytes = base64.b64decode(clean_base64, validate=True)

        # Save audio safely
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_bytes)
            temp_path = tmp.name

        # Load audio
        y, sr = librosa.load(temp_path, sr=16000, mono=True)

        pitch_std, flatness = analyze_audio(y, sr)

        # Heuristic decision
        if pitch_std < 20 and flatness < 0.02:
            result = "AI"
            confidence = 0.85
        else:
            result = "HUMAN"
            confidence = 0.90

        return {
            "result": result,
            "confidence": confidence,
            "pitch_variation": round(float(pitch_std), 2),
            "spectral_flatness": round(float(flatness), 4),
            "status": "Detection logic active"
        }

    except Exception:
        return {"error": "Invalid audio input"}

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

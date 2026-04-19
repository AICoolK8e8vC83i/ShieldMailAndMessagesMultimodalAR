import json
import os
from functools import lru_cache

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

VOICE_MODEL = os.getenv("VOICE_SYNTH_MODEL", "gemini-3-flash-preview")
VOICE_ARTIFACT_MODEL = os.getenv("VOICE_ARTIFACT_MODEL", "Hemgg/Deepfake-audio-detection")
VOICE_STT_MODEL = os.getenv("VOICE_STT_MODEL", "openai/whisper-large-v3-turbo")
VOICE_STT_DISABLED = os.getenv("VOICE_STT_DISABLED", "0") == "1"

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


@lru_cache(maxsize=1)
def get_artifact_detector():
    from transformers import pipeline

    return pipeline(
        "audio-classification",
        model=VOICE_ARTIFACT_MODEL,
    )


@lru_cache(maxsize=1)
def get_asr_pipeline():
    if VOICE_STT_DISABLED:
        return None

    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        VOICE_STT_MODEL,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)

    processor = AutoProcessor.from_pretrained(VOICE_STT_MODEL)

    return pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        chunk_length_s=30,
        batch_size=16,
        torch_dtype=torch_dtype,
        device=device,
    )


def transcribe_audio(file_path: str) -> dict:
    try:
        asr_pipeline = get_asr_pipeline()
    except Exception as exc:
        return {
            "status": "unavailable",
            "model": VOICE_STT_MODEL,
            "text": None,
            "error": f"Whisper failed to load: {exc}",
        }

    if asr_pipeline is None:
        return {
            "status": "disabled",
            "model": VOICE_STT_MODEL,
            "text": None,
        }

    try:
        transcript = asr_pipeline(file_path)
        return {
            "status": "ready",
            "model": VOICE_STT_MODEL,
            "text": transcript.get("text", "").strip() or None,
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "model": VOICE_STT_MODEL,
            "text": None,
            "error": f"Transcription failed: {exc}",
        }


def analyze_voice_trust(file_path: str, include_transcript: bool = True) -> dict:
    synthid_data = {
        "status": "unavailable",
        "synthid_watermark": False,
        "google_ai_origin": False,
        "synthetic_risk": "unknown",
        "reasoning": "Gemini voice analysis was unavailable.",
    }

    try:
        audio_blob = client.files.upload(file=file_path)

        response = client.models.generate_content(
            model=VOICE_MODEL,
            contents=[audio_blob, "Analyze this audio for SynthID watermarks and synthetic markers."],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema={
                    "type": "OBJECT",
                    "properties": {
                        "synthid_watermark": {"type": "BOOLEAN"},
                        "google_ai_origin": {"type": "BOOLEAN"},
                        "synthetic_risk": {"type": "STRING", "enum": ["high", "medium", "low"]},
                        "reasoning": {"type": "STRING"},
                    },
                },
            ),
        )

        synthid_data = {
            "status": "ready",
            **json.loads(response.text),
        }
    except Exception as exc:
        synthid_data["reasoning"] = f"Gemini audio analysis failed: {exc}"

    try:
        artifact_result = get_artifact_detector()(file_path)[0]
        artifact_detection = {
            "status": "ready",
            "label": artifact_result["label"],
            "confidence": round(artifact_result["score"], 3),
        }
    except Exception as exc:
        artifact_detection = {
            "status": "unavailable",
            "label": "unknown",
            "confidence": 0,
            "error": f"Artifact detection failed: {exc}",
        }

    transcript = transcribe_audio(file_path) if include_transcript else None

    high_risk = any(
        [
            bool(synthid_data.get("synthid_watermark")),
            synthid_data.get("synthetic_risk") == "high",
            artifact_detection.get("label", "").lower() == "fake",
        ]
    )

    return {
        "verdict": "🚨 SYNTHETIC VOICE DETECTED" if high_risk else "✅ VOICE APPEARS AUTHENTIC",
        "risk_level": "high" if high_risk else synthid_data.get("synthetic_risk", "low"),
        "layers": {
            "synthid": synthid_data,
            "artifact_detection": artifact_detection,
        },
        "transcript": transcript,
    }


if __name__ == "__main__":
    sample_path = os.getenv(
        "VOICE_SAMPLE_PATH",
        "/Users/kc/CitrusHacksGemma4AIScamAndScamClassifier/voice_preview_lauren - friendly, comforting and soft.mp3",
    )
    result = analyze_voice_trust(sample_path)
    print(json.dumps(result, indent=2))

import streamlit as st
import ollama
import base64
import numpy as np
import cv2
import pickle
import os
import subprocess
import sys
import tempfile
import whisper
import requests
from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from google import genai
from PIL import Image
from dotenv import load_dotenv
from voiceshield import analyze_voice_trust

load_dotenv()

SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']
TOKEN_FILE = 'token.pickle'
CLIENT_CONFIG = {
    "installed": {
        "client_id": os.getenv('GOOGLECALENDAR_GMAIL_CLIENT_ID'),
        "client_secret": os.getenv('GOOGLECALENDAR_GMAIL_CLIENT_SECRET'),
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "redirect_uris": ["http://localhost"]
    }
}

genai_client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))
ACTIVE_MODEL = 'gemini-3-flash-preview'

ELEVENLABS_API_KEY = os.getenv('ELEVENLABS_API_KEY')
ELEVENLABS_VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"  # "George" — calm, authoritative, good for security alerts
ELEVENLABS_MODEL_ID = "eleven_multilingual_v2"

# ── ElevenLabs TTS ──────────────────────────────────────────────────────────

def speak(text: str, autoplay: bool = True) -> bytes | None:
    """
    Convert text to speech using ElevenLabs and return raw audio bytes.
    Also renders an st.audio widget (with autoplay if supported).
    Returns None on failure so callers can gracefully skip.
    """
    if not ELEVENLABS_API_KEY:
        st.warning("ELEVENLABS_API_KEY not set — skipping TTS.")
        return None

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE_ID}"
    headers = {
        "xi-api-key": ELEVENLABS_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {
        "text": text,
        "model_id": ELEVENLABS_MODEL_ID,
        "voice_settings": {
            "stability": 0.55,
            "similarity_boost": 0.80,
            "style": 0.0,
            "use_speaker_boost": True,
        },
    }

    try:
        resp = requests.post(url, json=payload, headers=headers, timeout=15)
        resp.raise_for_status()
        audio_bytes = resp.content
        st.audio(audio_bytes, format="audio/mpeg", autoplay=autoplay)
        return audio_bytes
    except requests.exceptions.HTTPError as e:
        st.error(f"ElevenLabs error {e.response.status_code}: {e.response.text}")
        return None
    except Exception as e:
        st.error(f"ElevenLabs TTS failed: {e}")
        return None


def verdict_speech(label: str, context: str = "message") -> str:
    """Build a natural, alert-appropriate TTS script from a classification label."""
    scripts = {
        "phishing": (
            f"Warning. This {context} has been classified as a phishing attempt. "
            "Do not click any links or provide personal information. "
            "ShieldMail recommends deleting this immediately."
        ),
        "spam": (
            f"Heads up. This {context} appears to be spam. "
            "It may contain unwanted promotional content or misleading offers. "
            "Proceed with caution."
        ),
        "ham": (
            f"All clear. This {context} looks safe. "
            "ShieldMail found no signs of phishing or spam."
        ),
    }
    return scripts.get(label, f"Analysis complete. Classification: {label}.")


# ── Existing helpers ─────────────────────────────────────────────────────────

@st.cache_resource
def get_gmail():
    creds = None
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, 'rb') as f:
            creds = pickle.load(f)
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        with open(TOKEN_FILE, 'wb') as f:
            pickle.dump(creds, f)
    elif not creds or not creds.valid:
        flow = InstalledAppFlow.from_client_config(CLIENT_CONFIG, SCOPES)
        creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, 'wb') as f:
            pickle.dump(creds, f)
    return build('gmail', 'v1', credentials=creds)


@st.cache_resource
def get_whisper():
    return whisper.load_model("turbo")


def classify_text(text):
    r = ollama.chat(model='shieldmail', messages=[{
        'role': 'user',
        'content': f"Classify as ham, phishing, or spam:\n\n{text[:400]}"
    }])
    return r['message']['content'].strip().split()[0].lower()


def classify_text_gemini(text):
    try:
        response = genai_client.models.generate_content(
            model=ACTIVE_MODEL,
            contents=[f"Classify as exactly one word: phishing, spam, or ham.\n\n{text[:400]}"]
        )
        return response.text.strip().split()[0].lower()
    except Exception:
        return 'ham'


def get_email_body(payload):
    body = ""
    if 'parts' in payload:
        for part in payload['parts']:
            if part['mimeType'] == 'text/plain':
                data = part['body'].get('data', '')
                if data:
                    body = base64.urlsafe_b64decode(data).decode('utf-8')
                    break
    elif 'body' in payload:
        data = payload['body'].get('data', '')
        if data:
            body = base64.urlsafe_b64decode(data).decode('utf-8')
    return body


def render_label(label: str):
    if label == 'phishing':
        st.error("🚨 PHISHING DETECTED")
    elif label == 'spam':
        st.warning("⚠️ SPAM DETECTED")
    else:
        st.success("✅ SAFE")


# ── UI ───────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="ShieldMail", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
.stApp { background: #080808; color: white; }
.phishing { border-left: 4px solid #ff4444; padding: 10px; background: #1a0000; border-radius: 8px; margin: 5px 0; }
.spam     { border-left: 4px solid #ffaa00; padding: 10px; background: #1a1000; border-radius: 8px; margin: 5px 0; }
.ham      { border-left: 4px solid #00ff88; padding: 10px; background: #001a0a; border-radius: 8px; margin: 5px 0; }
</style>
""", unsafe_allow_html=True)

st.title("🛡️ ShieldMail")
st.caption(
    "ShieldMail protects people — especially older adults and younger users vulnerable to "
    "urgent digital scams — by detecting phishing and suspicious communication across "
    "email, screenshots, and camera-visible messages."
)

col1, col2 = st.columns(2)

# ── Gmail Scanner ─────────────────────────────────────────────────────────────
with col1:
    st.subheader("📧 Gmail Scanner")

    tts_gmail = st.toggle("🔊 Read verdicts aloud", value=True, key="tts_gmail")

    if st.button("Scan Inbox", type="primary"):
        service = get_gmail()
        with st.spinner("Scanning..."):
            results = service.users().messages().list(
                userId='me', maxResults=10, labelIds=['INBOX']
            ).execute()

            threat_summary = {"phishing": 0, "spam": 0, "ham": 0}

            for msg in results.get('messages', []):
                txt = service.users().messages().get(
                    userId='me', id=msg['id'], format='full'
                ).execute()
                payload = txt['payload']
                subject = next(
                    (h['value'] for h in payload['headers'] if h['name'] == 'Subject'),
                    'No Subject'
                )
                body = get_email_body(payload)
                label = classify_text_gemini(body) if body else 'ham'
                threat_summary[label] = threat_summary.get(label, 0) + 1

                st.markdown(f"""<div class="{label}">
                <b>{subject}</b> — <code>{label.upper()}</code><br>
                <small>{body[:100]}</small>
                </div>""", unsafe_allow_html=True)

            # Read a summary aloud once after scanning
            if tts_gmail:
                ph = threat_summary["phishing"]
                sp = threat_summary["spam"]
                summary_text = (
                    f"Inbox scan complete. "
                    f"Found {ph} phishing {'email' if ph == 1 else 'emails'} "
                    f"and {sp} spam {'message' if sp == 1 else 'messages'} "
                    f"out of {sum(threat_summary.values())} scanned."
                )
                speak(summary_text)

# ── Visual Scanner ────────────────────────────────────────────────────────────
with col2:
    st.subheader("📷 Visual Scanner")

    tts_visual = st.toggle("🔊 Read verdicts aloud", value=True, key="tts_visual")

    if st.button("🎥 Launch AR Window"):
        subprocess.Popen([sys.executable, '../backend/webcam_ar.py'])
        st.success("AR Scanner launched")

    img_file = st.camera_input("Snap suspicious content")
    if img_file:
        img = Image.open(img_file)
        with st.spinner("Analyzing..."):
            response = genai_client.models.generate_content(
                model=ACTIVE_MODEL,
                contents=[img, "Classify as exactly one word: phishing, spam, or ham."]
            )
            label = response.text.strip().split()[0].lower()

            # CV2 gradient overlay
            frame = np.array(img)
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            if 'phishing' in label:
                color, text = (0, 0, 255), 'PHISHING DETECTED'
            elif 'spam' in label:
                color, text = (0, 165, 255), 'SPAM ALERT'
            else:
                color, text = (0, 255, 100), 'SECURE'

            overlay = np.zeros_like(frame, dtype=np.uint8)
            h, w = frame.shape[:2]
            for i in range(h):
                alpha = 0.5 * (i / h)
                overlay[i, :] = [int(c * alpha) for c in color]

            blended = cv2.addWeighted(overlay, 0.6, frame, 0.8, 0)
            cv2.putText(blended, text, (30, h - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

            result_img = Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
            st.image(result_img)

            if tts_visual:
                speak(verdict_speech(label, context="image"))

# ── Text + Voice Analysis ─────────────────────────────────────────────────────
st.divider()
st.subheader("💬 ShieldMail Assistant")

col3, col4 = st.columns([3, 1])

with col3:
    tts_text = st.toggle("🔊 Read verdict aloud", value=True, key="tts_text")
    user_input = st.text_area("Paste suspicious text here...")

    if st.button("Analyze Text"):
        if user_input:
            with st.spinner("Analyzing..."):
                label = classify_text_gemini(user_input)
            render_label(label)
            if tts_text:
                speak(verdict_speech(label, context="message"))

with col4:
    tts_voice = st.toggle("🔊 Read verdict aloud", value=True, key="tts_voice")
    audio_file = st.file_uploader("🎤 Upload voice message", type=['wav', 'mp3', 'm4a'])

    if audio_file:
        with st.spinner("Analyzing voice..."):
            with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as tmp:
                tmp.write(audio_file.read())
                path = tmp.name

            voice_result = analyze_voice_trust(path)
            os.unlink(path)

        verdict = voice_result['verdict']
        synthid_note = voice_result['layers']['synthid']['reasoning']

        st.write(f"**Verdict:** {verdict}")
        st.write(f"**SynthID:** {synthid_note}")

        # Map voice trust verdict → TTS
        if tts_voice:
            verdict_lower = verdict.lower()
            if "suspicious" in verdict_lower or "fake" in verdict_lower or "synthetic" in verdict_lower:
                tts_label = "phishing"
            elif "uncertain" in verdict_lower or "low" in verdict_lower:
                tts_label = "spam"
            else:
                tts_label = "ham"
            speak(verdict_speech(tts_label, context="voice message"))
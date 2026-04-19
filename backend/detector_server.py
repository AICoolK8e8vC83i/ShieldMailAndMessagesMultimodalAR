import base64
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import ollama
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from pydantic import BaseModel

try:
    from .voiceshield import analyze_voice_trust
except ImportError:
    from voiceshield import analyze_voice_trust

load_dotenv()

SCOPES = ["https://www.googleapis.com/auth/gmail.readonly"]
TOKEN_FILE = "token.pickle"

CLIENT_CONFIG = {
    "installed": {
        "client_id": os.environ.get("GOOGLECALENDAR_GMAIL_CLIENT_ID"),
        "client_secret": os.environ.get("GOOGLECALENDAR_GMAIL_CLIENT_SECRET"),
        "auth_uri": "https://accounts.google.com/o/oauth2/auth",
        "token_uri": "https://oauth2.googleapis.com/token",
        "redirect_uris": ["http://localhost"],
    }
}

service = None
ar_process = None
gmail_startup_error = None


def get_gmail_service():
    creds = None
    if os.path.exists(TOKEN_FILE):
        with open(TOKEN_FILE, "rb") as file_handle:
            creds = pickle.load(file_handle)

    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
        with open(TOKEN_FILE, "wb") as file_handle:
            pickle.dump(creds, file_handle)
    elif not creds or not creds.valid:
        from google_auth_oauthlib.flow import InstalledAppFlow

        flow = InstalledAppFlow.from_client_config(CLIENT_CONFIG, SCOPES)
        creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, "wb") as file_handle:
            pickle.dump(creds, file_handle)

    return build("gmail", "v1", credentials=creds)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global service, gmail_startup_error
    try:
        service = get_gmail_service()
        gmail_startup_error = None
    except Exception as exc:
        service = None
        gmail_startup_error = str(exc)
        print(f"Gmail service unavailable at startup: {exc}")
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextRequest(BaseModel):
    text: str


def classify_text(text: str) -> str:
    response = ollama.chat(
        model="shieldmail",
        messages=[
            {
                "role": "user",
                "content": f"Classify as ham, phishing, or spam:\n\n{text[:400]}",
            }
        ],
    )
    return response["message"]["content"].strip().split()[0].lower()


def get_email_body(payload):
    body = ""
    if "parts" in payload:
        for part in payload["parts"]:
            if part["mimeType"] == "text/plain":
                data = part["body"].get("data", "")
                if data:
                    body = base64.urlsafe_b64decode(data).decode("utf-8")
                    break
    elif "body" in payload:
        data = payload["body"].get("data", "")
        if data:
            body = base64.urlsafe_b64decode(data).decode("utf-8")
    return body


def get_backend_path(name: str) -> Path:
    return Path(__file__).resolve().with_name(name)


@app.post("/classify/text")
async def classify_endpoint(req: TextRequest):
    label = classify_text(req.text)
    return {"label": label, "input_type": "text"}


@app.get("/scan/gmail")
async def scan_gmail(n: int = 10):
    if service is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Gmail scanner is unavailable. "
                f"Startup error: {gmail_startup_error or 'unknown error'}"
            ),
        )

    results_list = service.users().messages().list(
        userId="me",
        maxResults=n,
        labelIds=["INBOX"],
    ).execute()

    emails = []
    for msg in results_list.get("messages", []):
        txt = service.users().messages().get(
            userId="me",
            id=msg["id"],
            format="full",
        ).execute()

        payload = txt["payload"]
        subject = next(
            (header["value"] for header in payload["headers"] if header["name"] == "Subject"),
            "No Subject",
        )
        body = get_email_body(payload)
        label = classify_text(body) if body else "ham"

        emails.append(
            {
                "subject": subject,
                "label": label,
                "preview": body[:150],
            }
        )

    return {"emails": emails}


@app.post("/ar/launch")
async def launch_ar_scanner():
    global ar_process

    if ar_process is not None and ar_process.poll() is None:
        return {
            "status": "running",
            "message": "ShieldMail AR is already open.",
        }

    script_path = get_backend_path("webcam_ar.py")
    if not script_path.exists():
        raise HTTPException(status_code=404, detail="webcam_ar.py was not found.")

    try:
        ar_process = subprocess.Popen(
            [sys.executable, str(script_path)],
            cwd=str(script_path.parent),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not launch AR scanner: {exc}") from exc

    return {
        "status": "launched",
        "message": "ShieldMail AR launched in a separate window.",
    }


@app.post("/voice/analyze")
async def voice_analyze(file: UploadFile = File(...)):
    suffix = Path(file.filename or "sample.wav").suffix or ".wav"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        shutil.copyfileobj(file.file, temp_file)
        temp_path = temp_file.name

    try:
        result = analyze_voice_trust(temp_path, include_transcript=True)
        return {
            "file_name": file.filename or Path(temp_path).name,
            **result,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Voice analysis failed: {exc}") from exc
    finally:
        await file.close()
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.get("/")
async def root():
    return {"message": "ShieldMail backend is running."}

@app.get("/health")
async def health():
    return {
        "status": "online",
        "gmail_ready": service is not None,
        "gmail_error": gmail_startup_error,
    }

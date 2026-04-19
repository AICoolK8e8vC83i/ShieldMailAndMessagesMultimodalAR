import cv2
import numpy as np
import os
from PIL import Image
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.environ.get('GEMINI_API_KEY'))
ACTIVE_MODEL = 'gemini-3-flash-preview' 

cap = cv2.VideoCapture(0)
current_label = None

def classify_frame(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    prompt = (
        "Classify this text/image as exactly one word: 'phishing', 'spam', or 'ham'. "
        "phishing=malicious, spam=junk, ham=safe."
    )
    try:
        response = client.models.generate_content(
            model=ACTIVE_MODEL,
            contents=[pil_img, prompt]
        )
        return response.text.strip().lower().split()[0].replace('.', '')
    except Exception as e:
        print(f"Inference Error: {e}")
        return "ham"

def apply_gradient(frame, label):
    overlay = np.zeros_like(frame, dtype=np.uint8)
    h, w = frame.shape[:2]
    if 'phishing' in label:
        color, text = (0, 0, 255), '🚨 PHISHING DETECTED'
    elif 'spam' in label:
        color, text = (0, 165, 255), '⚠️ SPAM ALERT'
    else:
        color, text = (0, 255, 100), '✅ SECURE'
    for i in range(h):
        alpha = 0.5 * (i / h)
        overlay[i, :] = [int(c * alpha) for c in color]
    blended = cv2.addWeighted(overlay, 0.6, frame, 0.8, 0)
    cv2.putText(blended, text, (30, h-50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 3)
    return blended

def draw_snap_button(frame):
    h, w = frame.shape[:2]
    cx, cy = w//2, h-60
    cv2.circle(frame, (cx, cy), 35, (255,255,255), 3)
    cv2.circle(frame, (cx, cy), 28, (255,255,255), -1)
    return frame, (cx, cy)

# Mouse callback needs access to the latest frame and button position
latest_frame = None
button_pos = (0, 0)
def on_click(event, x, y, flags, param):
    global current_label, latest_frame, button_pos
    bx, by = button_pos
    if event == cv2.EVENT_LBUTTONDOWN:
        if ((x-bx)**2 + (y-by)**2) < 35**2:
            print("Scanning...")
            current_label = classify_frame(latest_frame)

cv2.namedWindow('ShieldMail AR v3.1')
cv2.setMouseCallback('ShieldMail AR v3.1', on_click)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    latest_frame = frame.copy()
    display = apply_gradient(frame, current_label) if current_label else frame.copy()
    display, button_pos = draw_snap_button(display)
    cv2.putText(display, "S=Scan Q=Quit", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow('ShieldMail AR v3.1', display)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        print("Scanning...")
        current_label = classify_frame(frame)
        print(f"Result: {current_label.upper()}")

cap.release()
cv2.destroyAllWindows()
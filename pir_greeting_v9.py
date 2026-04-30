#!/usr/bin/env python3
"""
pir_greeting_v9.py
PIR → Face Recognition → Qwen greeting → ElevenLabs TTS
                       → OpenClaw WebSocket (direct, no CLI)
                       → Telegram Bot API (direct, no CLI)
"""

import os, time, threading, subprocess, tempfile, datetime, logging, pickle
import random, uuid, json
import numpy as np
import cv2
import face_recognition
import requests
from gpiozero import MotionSensor
from picamera2 import Picamera2
from openai import OpenAI
from elevenlabs.client import ElevenLabs
import websocket   # pip install websocket-client

# ── Config ────────────────────────────────────────────────────────────────────
PIR_PIN            = 26
ENCODINGS_PATH     = "/face_recognition/encodings.pickle"  ##edit to your own path
CAPTURE_DIR        = "/tmp/face_captures"
COOLDOWN           = 8
SETTLE_FRAMES      = 30
CAPTURE_W          = 1640
CAPTURE_H          = 1232
THRESHOLD          = 0.58

QWEN_API_KEY       = "you_api_key"
QWEN_BASE_URL      = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL         = "qwen-plus" ##here you change the model
MAX_HISTORY        = 6

ELEVENLABS_API_KEY = "your_api_key"
VOICE_ID           = "JBFqnCBsd6RMkjVDRZzb" ##default voice Bill

# OpenClaw – direct WebSocket (no CLI)
OPENCLAW_WS        = "ws://127.0.0.1:18789"
OPENCLAW_TOKEN     = "your_token"
OPENCLAW_AGENT     = "your_agent_name"

# Telegram – direct Bot API (no CLI)
TELEGRAM_BOT_TOKEN = "your_telegram_token"
TELEGRAM_CHAT_ID   = "your_chat_id"

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
os.makedirs(CAPTURE_DIR, exist_ok=True)

# ── Load face encodings ───────────────────────────────────────────────────────
with open(ENCODINGS_PATH, "rb") as f:
    data = pickle.load(f)
known_enc   = data.get("encodings") or data.get("embeddings") or []
known_names = data.get("names")     or data.get("labels")     or []
log.info(f"Loaded {len(known_enc)} encodings for: {sorted(set(known_names))}")

# ── Clients ───────────────────────────────────────────────────────────────────
qwen   = OpenAI(api_key=QWEN_API_KEY, base_url=QWEN_BASE_URL)
eleven = ElevenLabs(api_key=ELEVENLABS_API_KEY)

# ── Camera ────────────────────────────────────────────────────────────────────
pir    = MotionSensor(PIR_PIN)
picam2 = Picamera2()
config = picam2.create_video_configuration(
    main={"size": (CAPTURE_W, CAPTURE_H), "format": "RGB888"},
    controls={"FrameRate": 5, "AeEnable": True, "AwbEnable": True},
)
picam2.configure(config)
picam2.start()
log.info(f"Settling AEC ({SETTLE_FRAMES} frames)…")
for _ in range(SETTLE_FRAMES):
    picam2.capture_array()
time.sleep(0.5)
log.info("Camera ready.")


# ── Preprocessing (v5 pipeline) ───────────────────────────────────────────────
def gamma_correct(rgb, gamma=2.2):
    lut = np.array([((i/255.0)**(1.0/gamma))*255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(rgb, lut)

def denoise(rgb):
    return cv2.fastNlMeansDenoisingColored(rgb, None, 6, 6, 7, 21)

def clahe_enhance(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

def preprocess(rgb):
    mean_lum = float(np.mean(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)))
    log.debug(f"Brightness: {mean_lum:.1f}/255")
    if mean_lum < 100:
        rgb = gamma_correct(rgb, gamma=2.5)
    return denoise(clahe_enhance(rgb))


# ── Face detection + recognition ──────────────────────────────────────────────
_capture_idx = 0

def recognize(frame_rgb):
    global _capture_idx
    _capture_idx += 1
    path = f"{CAPTURE_DIR}/capture_{_capture_idx:04d}_raw.jpg"
    cv2.imwrite(path, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    log.debug(f"Saved → {path}")

    processed = preprocess(frame_rgb)
    h, w = processed.shape[:2]

    for target_w, upsample in [(800,1),(640,1),(640,2),(500,2),(400,2)]:
        scale = target_w / w
        small = cv2.resize(processed, (target_w, int(h * scale)))
        locs  = face_recognition.face_locations(small,
                    number_of_times_to_upsample=upsample, model="hog")
        log.debug(f"w={target_w} up={upsample} → "
                  f"{'✓ '+str(len(locs)) if locs else '✗ none'}")
        if not locs:
            continue
        encs = face_recognition.face_encodings(small, locs, num_jitters=1, model="large")
        if not encs:
            continue
        best_name, best_dist = "unknown", 1.0
        for enc in encs:
            if not known_enc:
                break
            dists = face_recognition.face_distance(known_enc, enc)
            idx   = int(np.argmin(dists))
            dist  = float(dists[idx])
            log.debug(f"Closest: '{known_names[idx]}' dist={dist:.4f}")
            if dist < best_dist:
                best_dist = dist
                best_name = known_names[idx] if dist < THRESHOLD else "unknown"
        log.info(f"Recognised: '{best_name}' (dist={best_dist:.4f})")
        return best_name, best_dist, path

    log.warning("No face detected at any scale.")
    return "unknown", 1.0, path


# ── Qwen greeting ─────────────────────────────────────────────────────────────
_history: dict = {}

SYSTEM_KNOWN = """You are a warm, friendly smart-home door greeter.
Speak in 1-2 sentences, naturally. Use the person's name once.
Vary every greeting — welcome home, comment on the time, ask how their day was,
say something playful. Never repeat. No emoji."""

SYSTEM_UNKNOWN = """You are a polite but cautious smart-home door greeter.
Speak in 1-2 sentences. Be welcoming but mention you don't recognise the visitor.
Vary responses — sometimes ask them to ring the bell, sometimes say the owner
has been notified. Never alarming. No emoji."""

def _tod():
    h = datetime.datetime.now().hour
    if h < 12: return "morning"
    if h < 17: return "afternoon"
    if h < 21: return "evening"
    return "night"

def generate_greeting(name: str) -> str:
    tod    = _tod()
    system = SYSTEM_KNOWN if name != "unknown" else SYSTEM_UNKNOWN
    user   = (f"It's {tod}. Greet {name} who just arrived home. Warm and varied."
              if name != "unknown"
              else f"It's {tod}. Unknown visitor at the door. Polite response.")
    history  = _history.get(name, [])
    messages = [{"role":"system","content":system}] + history[-MAX_HISTORY:]
    messages.append({"role":"user","content":user})
    try:
        resp = qwen.chat.completions.create(
            model=QWEN_MODEL, messages=messages, max_tokens=100, temperature=0.9)
        text = resp.choices[0].message.content.strip()
        _history.setdefault(name, [])
        _history[name] += [{"role":"user","content":user},
                            {"role":"assistant","content":text}]
        _history[name] = _history[name][-(MAX_HISTORY*2):]
        log.info(f"[QWEN] {text}")
        return text
    except Exception as e:
        log.warning(f"Qwen failed: {e}")
        if name != "unknown":
            return random.choice([f"Welcome home, {name}!",
                                   f"Good {tod}, {name}! Nice to see you.",
                                   f"Hey {name}, come on in!"])
        return random.choice(["Hello! Please ring the bell.",
                               "Hi there! The owner has been notified.",
                               f"Good {tod}! I don't recognise you — please wait."])


# ── ElevenLabs TTS ────────────────────────────────────────────────────────────
def speak(text: str):
    log.info(f"Speaking: {text}")
    try:
        audio_iter = eleven.text_to_speech.convert(
            text=text, voice_id=VOICE_ID,
            model_id="eleven_multilingual_v2",
            output_format="mp3_44100_128")
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            for chunk in audio_iter:
                if chunk: tmp.write(chunk)
            p = tmp.name
        subprocess.run(["ffplay","-nodisp","-autoexit","-loglevel","quiet", p])
        os.unlink(p)
    except Exception as e:
        log.warning(f"TTS failed: {e}")


# ── OpenClaw WebSocket – direct protocol (no CLI) ─────────────────────────────
def send_to_openclaw(message: str):
    """
    Authenticate with the gateway token and fire a one-shot chat.send.
    The gateway protocol:
      1. Server sends connect.challenge event
      2. Client sends req: connect with auth.token
      3. Server sends res: hello-ok
      4. Client sends req: chat.send  →  closes
    """
    done = threading.Event()

    def on_message(ws, raw):
        try:
            frame = json.loads(raw)
        except Exception:
            return

        ev = frame.get("event", "")
        ftype = frame.get("type", "")

        # Step 1: server challenges → send connect req with token
        if ev == "connect.challenge":
            connect = {
                "type": "req",
                "id":   str(uuid.uuid4()),
                "method": "connect",
                "params": {
                    "minProtocol": 3,
                    "maxProtocol": 3,
                    "client": {
                        "id":       "pir-greeter",
                        "version":  "1.0.0",
                        "platform": "linux",
                        "mode":     "operator"
                    },
                    "role":        "operator",
                    "scopes":      ["operator.read", "operator.write"],
                    "caps":        [],
                    "commands":    [],
                    "permissions": {},
                    "auth":        {"token": OPENCLAW_TOKEN},
                    "locale":      "en-US",
                    "userAgent":   "pir-greeter/1.0.0"
                }
            }
            ws.send(json.dumps(connect))
            log.debug("OpenClaw: sent connect req")

        # Step 2: hello-ok → send the message
        elif ftype == "res" and frame.get("ok") and \
             frame.get("payload", {}).get("type") == "hello-ok":
            chat = {
                "type":   "req",
                "id":     str(uuid.uuid4()),
                "method": "chat.send",
                "params": {
                    "text":    message,
                    "agentId": OPENCLAW_AGENT
                }
            }
            ws.send(json.dumps(chat))
            log.info(f"OpenClaw: sent chat.send to agent '{OPENCLAW_AGENT}'")
            done.set()
            ws.close()

    def on_error(ws, err):
        log.warning(f"OpenClaw WS error: {err}")
        done.set()

    def on_close(ws, *_):
        done.set()

    try:
        ws = websocket.WebSocketApp(
            OPENCLAW_WS,
            on_message=on_message,
            on_error=on_error,
            on_close=on_close,
        )
        t = threading.Thread(target=lambda: ws.run_forever(ping_timeout=5), daemon=True)
        t.start()
        done.wait(timeout=10)   # give up after 10 s
        if not done.is_set():
            log.warning("OpenClaw WS timed out.")
    except Exception as e:
        log.warning(f"OpenClaw notify failed: {e}")


# ── Telegram Bot API – direct (no CLI) ───────────────────────────────────────
def send_telegram(text: str, image_path: str | None = None):
    base = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"
    try:
        if image_path and os.path.exists(image_path):
            with open(image_path, "rb") as img:
                requests.post(f"{base}/sendPhoto",
                    data={"chat_id": TELEGRAM_CHAT_ID, "caption": text},
                    files={"photo": img}, timeout=15)
            log.info("Telegram photo sent.")
        else:
            requests.post(f"{base}/sendMessage",
                data={"chat_id": TELEGRAM_CHAT_ID, "text": text}, timeout=10)
            log.info("Telegram message sent.")
    except Exception as e:
        log.warning(f"Telegram failed: {e}")


# ── Notify both OpenClaw and Telegram (background) ────────────────────────────
def notify(name: str, dist: float, greeting: str, capture_path: str):
    tod   = _tod()
    ts    = datetime.datetime.now().strftime("%H:%M")
    known = name != "unknown"

    if known:
        oc_msg = (f"{name} arrived home at {ts} ({tod}). "
                  f"Door greeter said: '{greeting}'. "
                  f"Please start the arrival routine for {name}.")
    else:
        oc_msg = (f"⚠️ Unknown visitor at the door at {ts} ({tod}). "
                  f"Door greeter said: '{greeting}'. "
                  f"Confidence: {1-dist:.0%}. Owner should be alerted.")

    def _run():
        send_to_openclaw(oc_msg)
        if not known:
            tg_text = (f"⚠️ Unknown visitor at your door\n"
                       f"🕐 {ts} ({tod})\n"
                       f"Greeter said: \"{greeting}\"")
            send_telegram(tg_text, capture_path)

    threading.Thread(target=_run, daemon=True).start()


# ── Main loop ─────────────────────────────────────────────────────────────────
def main():
    last_greeted: dict = {}
    log.info("Watching for motion… (Ctrl-C to quit)")

    while True:
        pir.wait_for_motion()
        log.info("Motion detected!")

        try:
            frame = picam2.capture_array()
        except Exception as e:
            log.warning(f"Capture error: {e}"); time.sleep(1); continue

        name, dist, capture_path = recognize(frame)
        now = time.time()

        if now - last_greeted.get(name, 0) < COOLDOWN:
            log.info(f"Cooldown active for '{name}' — skipping.")
            try: pir.wait_for_inactive(timeout=10)
            except Exception: pass
            continue

        last_greeted[name] = now
        greeting = generate_greeting(name)

        speak(greeting)          # immediate, blocks until done
        notify(name, dist, greeting, capture_path)   # background

        try: pir.wait_for_inactive(timeout=12)
        except Exception: pass
        time.sleep(0.3)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log.info("\nStopped.")
    finally:
        picam2.stop()
        picam2.close()

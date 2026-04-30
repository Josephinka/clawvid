#!/usr/bin/env python3
"""
openclaw_bridge.py  –  Lightweight local HTTP bridge between pir_greeting and OpenClaw
Runs as a sidecar on the same Pi.  pir_greeting POSTs events here;
this bridge forwards them to OpenClaw via whichever interface it supports.

Start:  source ~/doc-env/bin/activate && python openclaw_bridge.py
"""

from http.server import HTTPServer, BaseHTTPRequestHandler
import json, threading, queue, time, os, datetime, requests
import logging

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [BRIDGE] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger()

# ── Config ────────────────────────────────────────────────────────────────────
BRIDGE_PORT      = 18800          # pir_greeting will POST here
OPENCLAW_HOST    = "127.0.0.1"
OPENCLAW_PORT    = 18789

# Set these once you know OpenClaw's interface:
OPENCLAW_HTTP_ENDPOINT = None     # e.g. "/api/trigger" — set if it's HTTP
OPENCLAW_WS_ENDPOINT   = None     # e.g. "/ws"          — set if it's WebSocket

# Telegram fallback for unknown visitor alerts (optional)
TELEGRAM_BOT_TOKEN = ""           # your bot token
TELEGRAM_CHAT_ID   = ""           # your chat id
CAPTURE_DIR        = "/tmp/face_captures"

# ── Event queue (non-blocking) ────────────────────────────────────────────────
event_queue: queue.Queue = queue.Queue()


# ── HTTP handler – receives events from pir_greeting ─────────────────────────
class BridgeHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        log.info(fmt % args)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body   = self.rfile.read(length)
        try:
            event = json.loads(body)
            event_queue.put(event)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')
            log.info(f"Event queued: {event.get('event')} / {event.get('person')}")
        except Exception as e:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(e)}).encode())

    def do_GET(self):
        """Health check"""
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status": "bridge running"}')


# ── OpenClaw forwarder ────────────────────────────────────────────────────────
def forward_to_openclaw_http(event: dict):
    """Forward via HTTP if OpenClaw has a REST endpoint."""
    url = f"http://{OPENCLAW_HOST}:{OPENCLAW_PORT}{OPENCLAW_HTTP_ENDPOINT}"
    try:
        r = requests.post(url, json=event, timeout=5)
        log.info(f"OpenClaw HTTP → {r.status_code}")
    except Exception as e:
        log.warning(f"OpenClaw HTTP failed: {e}")


def forward_to_openclaw_ws(event: dict):
    """Forward via WebSocket if OpenClaw uses ws://"""
    try:
        import websocket   # pip install websocket-client
        url = f"ws://{OPENCLAW_HOST}:{OPENCLAW_PORT}{OPENCLAW_WS_ENDPOINT}"
        ws  = websocket.create_connection(url, timeout=5)
        ws.send(json.dumps(event))
        ws.close()
        log.info("OpenClaw WS → sent")
    except Exception as e:
        log.warning(f"OpenClaw WS failed: {e}")


def send_telegram(event: dict, image_path: str | None = None):
    """Send Telegram alert for unknown visitors."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    tod  = event.get("time_of_day", "")
    ts   = event.get("timestamp", "")
    text = (f"🚨 *Unknown visitor* at the door\n"
            f"Time: {tod} ({ts})\n"
            f"Confidence: {event.get('confidence', '?'):.2f}")
    try:
        if image_path and os.path.exists(image_path):
            with open(image_path, "rb") as img:
                requests.post(
                    f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto",
                    data={"chat_id": TELEGRAM_CHAT_ID, "caption": text,
                          "parse_mode": "Markdown"},
                    files={"photo": img},
                    timeout=10,
                )
        else:
            requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
                data={"chat_id": TELEGRAM_CHAT_ID, "text": text,
                      "parse_mode": "Markdown"},
                timeout=10,
            )
        log.info("Telegram alert sent.")
    except Exception as e:
        log.warning(f"Telegram failed: {e}")


# ── Event processor thread ────────────────────────────────────────────────────
def process_events():
    while True:
        try:
            event = event_queue.get(timeout=1)
        except queue.Empty:
            continue

        person    = event.get("person", "unknown")
        ev_type   = event.get("event", "arrival")
        capture   = event.get("capture_path")

        log.info(f"Processing: {ev_type} / person={person}")

        # 1. Forward to OpenClaw (use whichever method works)
        if OPENCLAW_HTTP_ENDPOINT:
            forward_to_openclaw_http(event)
        elif OPENCLAW_WS_ENDPOINT:
            forward_to_openclaw_ws(event)
        else:
            # Neither confirmed yet – just log the event payload
            log.info(f"[PENDING OpenClaw method] Event payload:\n"
                     f"{json.dumps(event, indent=2)}")

        # 2. Telegram alert for unknown visitors
        if person == "unknown":
            send_telegram(event, capture)

        event_queue.task_done()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    t = threading.Thread(target=process_events, daemon=True)
    t.start()

    server = HTTPServer(("127.0.0.1", BRIDGE_PORT), BridgeHandler)
    log.info(f"Bridge listening on http://127.0.0.1:{BRIDGE_PORT}")
    log.info("POST events to / — GET / for health check")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Bridge stopped.")

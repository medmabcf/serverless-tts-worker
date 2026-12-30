"""Presigned-URL flow: voice download + result uploads via a local HTTP server."""
import http.server
import threading

import _setup
import handler

voice_path = _setup.make_voice(9, "voice.mp3")
store = {}


class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        with open(voice_path, "rb") as f:
            d = f.read()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(d)

    def do_PUT(self):
        store[self.path] = (self.headers["Content-Type"], self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.end_headers()

    def log_message(self, *a):
        pass


srv = http.server.HTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_port}"
r = handler.handler({"input": {
    "ref_audio_url": f"{url}/voice.mp3",
    "script": [{"scene": "s01", "section": 0, "start": 0, "end": 2, "text": "Hello there."}],
    "options": {"return_scene_clips": True},
    "output_upload_url": f"{url}/out.zip", "clips_upload_url": f"{url}/clips.zip"}})
print(r)
print({k: (v[0], len(v[1])) for k, v in store.items()})
assert r.get("uploaded") and r.get("clips_uploaded") and "output_base64" not in r
assert store["/out.zip"][0] == "application/zip" and store["/out.zip"][1][:2] == b"PK"
print("UPLOAD TEST PASSED")

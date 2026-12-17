"""Call a running `donglaotts serve`:  python examples/api_client.py http://localhost:8000 me "Xin chào" out.wav [API_KEY]"""

import sys

import requests

base, voice, text, out = sys.argv[1:5]
headers = {"Authorization": f"Bearer {sys.argv[5]}"} if len(sys.argv) > 5 else {}
r = requests.post(f"{base}/api/tts", data={"text": text, "voice": voice}, headers=headers, timeout=120)
r.raise_for_status()
open(out, "wb").write(r.content)
print(f"{out}: {r.headers.get('X-Audio-Seconds')}s")

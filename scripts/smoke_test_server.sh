#!/usr/bin/env bash
# Smoke test of a running `donglaotts serve`: every model listed by /api/info must synthesize a valid WAV.
#   scripts/smoke_test_server.sh [BASE_URL]        default http://127.0.0.1:8000 ; env API_KEY if the server needs one
# Exit code 0 = all good, 1 = at least one check failed.
set -u
BASE=${1:-http://127.0.0.1:8000}
AUTH=(); [ -n "${API_KEY:-}" ] && AUTH=(-H "Authorization: Bearer $API_KEY")
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
fail=0
ok()  { echo "  PASS  $*"; }
bad() { echo "  FAIL  $*"; fail=1; }

echo "== $BASE"
curl -fsS -m 10 "$BASE/health" >/dev/null && ok "/health" || { bad "/health unreachable"; exit 1; }
curl -fsS -m 10 "${AUTH[@]}" "$BASE/api/info" -o "$TMP/info.json" && ok "/api/info" || { bad "/api/info"; exit 1; }

models=$(python3 - "$TMP/info.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(" ".join(k for k, v in d["models"].items()))
rec = [k for k, v in d["models"].items() if v.get("recommended")]
print("RECOMMENDED=" + (rec[0] if rec else ""), file=sys.stderr)
PY
)
echo "  models: $models"
wanted="student"; [ "${EXPECT_GGUF:-1}" = 1 ] && wanted="student gguf-f16 gguf-q8_0 gguf-f32"   # EXPECT_GGUF=0: no C++ runtime on purpose
for want in $wanted; do
  case " $models " in *" $want "*) ;; *) bad "model '$want' is not offered";; esac
done

for m in $models; do
  code=$(curl -sS -m "${TTS_TIMEOUT:-600}" "${AUTH[@]}" -o "$TMP/$m.wav" -w "%{http_code}" \
        -F 'text=Xin chào các bạn, đây là bài kiểm tra.' -F 'voice=preset:nhu-ai' -F "variant=$m" "$BASE/api/tts")
  size=$(stat -c %s "$TMP/$m.wav" 2>/dev/null || echo 0)
  magic=$(head -c 4 "$TMP/$m.wav" 2>/dev/null)
  if [ "$code" = 200 ] && [ "$size" -gt 10000 ] && [ "$magic" = RIFF ]; then ok "tts $m ($size bytes)"
  else bad "tts $m -> HTTP $code, $size bytes: $(head -c 300 "$TMP/$m.wav")"; fi
done

code=$(curl -s -m 60 "${AUTH[@]}" -o /dev/null -w "%{http_code}" -H 'Content-Type: application/json' \
      -d '{"input":"Xin chào","voice":"preset:nhu-ai"}' "$BASE/v1/audio/speech")
[ "$code" = 200 ] && ok "/v1/audio/speech" || bad "/v1/audio/speech -> $code"

[ $fail = 0 ] && echo "ALL PASSED" || echo "SOME CHECKS FAILED"
exit $fail

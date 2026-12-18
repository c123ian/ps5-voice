import sounddevice as sd, numpy as np, threading, time, re, os, pathlib, keyboard
from faster_whisper import WhisperModel
from piper import PiperVoice, SynthesisConfig
from openwakeword.model import Model
from openai import OpenAI

def load_env(path=".env"):
    "Load .env into os.environ for keys that aren't already set."
    p = pathlib.Path(path)
    if not p.exists(): return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())

load_env()

sys_msg = {"role":"system","content":"You are a voice assistant. Written to be spoken aloud: conversational, with natural punctuation. An occasional 'hmm' or 'well,' is fine. No lists, markdown, or emoji. You have no tools and no internet access — answer from your own knowledge. For live data you cannot know (current weather, live scores, breaking news), say so briefly and naturally, like 'I don't have live data for that one.'"}

client = OpenAI(
    api_key=os.environ.get("NEARAI_API_KEY", ""),
    base_url=os.environ.get("NEARAI_BASE_URL", "https://cloud-api.near.ai/v1"),
    timeout=120.0,
    max_retries=0,
)
NEARAI_MODEL = os.environ.get("NEARAI_MODEL", "Qwen/Qwen3.8-27B-abliterated")

sr = 16000

print("loading models...")
stt = WhisperModel("base", device="cpu", compute_type="int8")
voice = PiperVoice.load("en_GB-vctk-medium.onnx")
syn = SynthesisConfig(speaker_id=0)
ww = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")

def record(chunk=1024, silence_sec=1.2, thresh=0.015, start_thresh=0.03, max_sec=30):
    "Record until ~silence_sec of quiet after speech, or max_sec."
    frames = []
    state = dict(started=False, silent=0.0, stop=False)
    def cb(indata, *a):
        frames.append(indata.copy())
        level = float(np.abs(indata).max())
        if level > start_thresh: state['started'] = True
        if state['started']: state['silent'] = state['silent'] + chunk/sr if level < thresh else 0.0
        if state['silent'] >= silence_sec: state['stop'] = True
    with sd.InputStream(samplerate=sr, channels=1, dtype='float32', blocksize=chunk, callback=cb):
        t0 = time.time()
        while not state['stop'] and time.time() - t0 < max_sec: time.sleep(0.05)
    return np.concatenate(frames)[:,0] if frames else np.zeros(1, dtype='float32')

def listen_for_wake(thresh=0.5, chunk=1280):
    "Listen passively until the wake word is heard."
    with sd.InputStream(samplerate=sr, channels=1, dtype='int16', blocksize=chunk) as stream:
        while True:
            data,_ = stream.read(chunk)
            pred = ww.predict(data[:,0])
            if pred.get("hey_jarvis", 0) > thresh: return

def transcribe(a):
    segs,_ = stt.transcribe(a, language="en")
    return " ".join(s.text for s in segs).strip()

hist = []
def ask(text):
    "One NEAR AI chat turn; hist keeps the conversation going"
    messages = [sys_msg, *hist, {"role":"user","content":text}]
    try:
        response = client.chat.completions.create(
            model=NEARAI_MODEL,
            messages=messages,
            max_tokens=4096,
        )
    except Exception as e:
        print(f"  NEAR AI error: {e}")
        return ""
    reply = (response.choices[0].message.content or "").strip()
    if reply:
        hist.extend([messages[-1], {"role":"assistant","content":reply}])
    return reply

def for_speech(t):
    "Clean markdown for reading aloud; code-heavy replies become a screen pointer"
    if len(re.findall(r'```', t)) >= 2 and len(t) > 400:
        return "That one's code-heavy, so I've put it on screen rather than reading it aloud."
    t = re.sub(r'```.*?```', ' code block ', t, flags=re.S)
    t = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', t)
    t = re.sub(r'^\s*[-*+]\s+', '', t, flags=re.M)
    t = re.sub(r'[#*_`>|]', '', t)
    t = t.replace('---', '. ').replace(' -- ', ', ').replace(' - ', ', ')
    return ' '.join(t.split())

def say(text):
    chunks = [np.frombuffer(c.audio_int16_bytes, dtype=np.int16) for c in voice.synthesize(text, syn_config=syn)]
    sd.play(np.concatenate(chunks), voice.config.sample_rate); sd.wait()

_paused = threading.Event()

def _toggle_pause():
    if _paused.is_set():
        _paused.clear()
        say("Assistant ready.")
        print("  [resumed]")
    else:
        _paused.set()
        say("Assistant paused.")
        print("  [paused]")

keyboard.add_hotkey("pause", _toggle_pause)

print("Listening for 'hey jarvis'... Pause/Break to pause/resume, Ctrl+C to quit")
while True:
    if _paused.is_set():
        time.sleep(0.1)
        continue
    listen_for_wake()
    if _paused.is_set():
        continue
    print("  Listening...")
    a = record()
    text = transcribe(a)
    print(f"  you: {text}")
    if not text: continue
    print("  Thinking...")
    reply = ask(text)
    if not reply: print("  ps5: (no reply)"); continue
    print(f"  ps5: {reply}")
    print("  Speaking...")
    say(for_speech(reply))

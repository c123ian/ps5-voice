import os, pathlib, httpx

# Load .env if present (NEARAI_API_KEY)
p = pathlib.Path(".env")
if p.exists():
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

url = os.environ.get("NEARAI_BASE_URL", "https://cloud-api.near.ai/v1") + "/chat/completions"
msgs = [{"role":"system","content":"You are a voice assistant. Reply in one short sentence."},
        {"role":"user","content":"hey"}]
body = dict(model=os.environ.get("NEARAI_MODEL", "Qwen/Qwen3.8-27B-abliterated"), messages=msgs)
r = httpx.post(url, headers={"Authorization": f"Bearer {os.environ.get('NEARAI_API_KEY','')}"}, json=body, timeout=120)
r.raise_for_status()
print(r.json()["choices"][0]["message"]["content"])

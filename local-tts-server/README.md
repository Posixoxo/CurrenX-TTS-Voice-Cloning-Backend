# CurrenX TTS + Voice Cloning Backend

A FastAPI service that combines [Kokoro](https://github.com/hexgrad/kokoro) (local text-to-speech), [OpenVoice V2](https://github.com/myshell-ai/OpenVoice) (local zero-shot voice cloning), and the [Speechify TTS API](https://docs.sws.speechify.com/) (cloud text-to-speech & instant voice cloning) to turn text into speech using fixed local presets, multi-vector voice blends, cloud voices, or voices cloned from short user-uploaded audio samples.

## How it works

Three engines, routed cleanly by `voice` identifier format so cloud and local pipelines never disrupt one another:

1. **Kokoro (Local)** generates speech audio from text using a fixed bank of pre-trained voice presets (`af_heart`, `am_adam`, etc.), runtime multi-vector blends (`af_bella+af_nicole`), or custom celebrity blends (`celebrity_jolie`, `celebrity_Mayor`).
2. **OpenVoice V2's Tone Color Converter (Local)** takes Kokoro-generated speech and reshapes its timbre to match an uploaded reference audio clip *after* generation. This is zero-shot — no training step, no per-user model — it extracts a speaker embedding from the reference clip at request time and applies it directly.
3. **Speechify API (Cloud)** handles any `voice` prefixed with `speechify:` (e.g., `speechify:geffen_32` or a Speechify-cloned `speechify:<voice_id>`). The backend fetches Speechify audio, normalizes it to 24 kHz mono float32 PCM/WAV so it passes through the exact same pitch/speed slider DSP and Supabase logging pipeline as Kokoro, and streams chunks directly on `/api/tts/stream`.

```
text + voice="af_heart"                 →  Kokoro  →  Kokoro's af_heart audio (done)
text + voice="af_bella+af_nicole"       →  Kokoro (blended tensor)  →  blended audio (done)
text + voice="<uploaded sample URL>"    →  Kokoro (neutral preset)  →  OpenVoice tone conversion  →  cloned audio
text + voice="speechify:<voice_id>"     →  Speechify Cloud API (/v1/audio/speech or /stream)  →  24kHz normalized audio

```

### Why local OpenVoice cloning has a minimum text length

OpenVoice's speaker-embedding extractor needs a few seconds of audio to reliably compute an embedding. Since Kokoro's *output* length is driven by *input* text length, very short text produces audio too short to extract a usable embedding from. The backend enforces this with a hard duration check (`MIN_CLONE_AUDIO_SECONDS` in `main.py`, currently `4.0`s) and returns a `400` with a clear message rather than silently falling back to the wrong voice. The frontend mirrors this with a character-count nudge (`MIN_CLONE_TEXT_CHARS` in `App.jsx`) for `http(s)://` OpenVoice sample URLs only — Speechify presets and Speechify cloud clones work at any text length.

### Why `/api/tts/stream` handles Speechify streaming but not OpenVoice cloning

Streaming yields audio chunk-by-chunk as speech is generated:

* **Speechify (`speechify:*`)**: Supported natively on `/api/tts/stream` via Speechify's `/v1/audio/stream` endpoint (`audio/pcm`), with real-time pitch/speed buffer morphing when sliders are adjusted.
* **OpenVoice (`http(s)://` sample URLs)**: Not supported on `/stream`. OpenVoice's tone conversion needs the *complete* clip to extract a speaker embedding — there's no meaningful way to convert a partial chunk. Clone requests sent to `/stream` fall back to the neutral base preset, logged clearly server-side. Use `/api/tts/download` for anything involving a local OpenVoice cloned voice.

### Speechify Free Tier & Regional Constraints

* **Preset synthesis (`/v1/voices`, `/v1/audio/speech`, `/v1/audio/stream`)**: Works globally on Speechify's free API tier (`500k` characters/month on `simba-3.2` / `simba-english`).
* **Cloud voice cloning (`POST /v1/voices` via `/api/speechify/clone`)**: Requires a paid Speechify API tier (`voice_cloning_not_included` on free plans) and enforces regional IP checks (`voice_cloning_unavailable_in_region` from unsupported locations). On a free-tier key or restricted region, use the **Kokoro + OpenVoice V2 (Local Zero-Shot)** option in the UI, or rely on the graceful fallback in `/api/speechify/clone` to save the clone as a local OpenVoice sample.

## Project structure

```
local-tts-server/
├── main.py                  # FastAPI app — Kokoro, OpenVoice V2, Speechify routing & Supabase logging
├── requirements.txt         # Linux-targeted pinned dependencies
├── Dockerfile
├── .dockerignore
├── checkpoints_v2/          # OpenVoice V2 weights (gitignored — see setup below)
│   └── converter/
│       ├── config.json
│       └── checkpoint.pth
└── processed/               # OpenVoice's own runtime cache (gitignored, safe to delete anytime)

```

## Local development setup

### macOS (Apple Silicon) or Linux

Should be close to friction-free — modern PyPI wheels exist for everything on these platforms.

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

```

### macOS (Intel / x86_64)

**Read this before you `pip install`.** PyPI dropped Intel Mac wheel support for `llvmlite` (used by `numba`, used by `librosa`) after a certain version, and PyTorch stopped shipping Intel Mac wheels after `2.2.2`. Plain `pip install -r requirements.txt` **will fail** on this platform trying to compile these from source, which typically doesn't succeed without a full LLVM/cmake toolchain.

Use conda-forge instead, which still builds for Intel Mac:

```bash
# Install Miniforge if you don't have conda already
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-MacOSX-x86_64.sh
bash Miniforge3-MacOSX-x86_64.sh
# restart your terminal, then:

conda create -n tts-server python=3.11
conda activate tts-server
conda install -c conda-forge librosa=0.10.2   # pulls a working numba/llvmlite for this platform

pip install fastapi uvicorn python-dotenv kokoro soundfile pydub supabase requests
pip install torch==2.2.2 torchaudio==2.2.2     # last Intel Mac wheels PyTorch published
pip install git+https://github.com/myshell-ai/OpenVoice.git --no-deps
pip install wavmark faster-whisper inflect unidecode eng_to_ipa pypinyin cn2an jieba langid
pip install "transformers==4.46.3"             # newer transformers requires torch>=2.4, which Intel Mac can't get
conda install -c conda-forge "numpy<2"         # torch 2.2.2 predates NumPy 2.0's ABI change

```

This is why `requirements.txt` in this repo targets **Linux deployment specifically** and uses newer, unrestricted versions — it is not meant to be installed as-is on an Intel Mac.

### Environment variables

Create a `.env` file one directory above `local-tts-server/` (i.e., at the `voice-clone-app` root), containing:

```env
VITE_SUPABASE_URL=your-project.supabase.co
VITE_SUPABASE_SERVICE_ROLE_KEY=your-service-role-key
SPEECHIFY_API_KEY=your-speechify-api-key
SPEECHIFY_MODEL=simba-3.2

```

* `VITE_SUPABASE_SERVICE_ROLE_KEY` (not the anon key) is required — the backend writes directly to `audio_generation_logs` storage and the `tts_logs` table.
* `SPEECHIFY_API_KEY` enables all `speechify:*` voices and `/api/speechify/*` endpoints. If omitted, local Kokoro and OpenVoice routes continue working normally.
* `SPEECHIFY_MODEL` defaults to `simba-3.2` (can also be set to `simba-english` or `simba-multilingual`).

### Download the OpenVoice checkpoint

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='myshell-ai/OpenVoiceV2', local_dir='checkpoints_v2')"

```

~131MB, one-time. Cloning is disabled gracefully (presets and Speechify voices still work) if this is missing — check server startup logs for `OpenVoice V2 converter loaded and ready` vs a `[WARNING]` line.

### Run it

```bash
python main.py

```

Server starts on `http://localhost:8000`.

## API reference

### `GET /api/speechify/voices`

Fetches available Speechify studio voices and normalizes both list and paginated envelope (`items` / `voices` / `data`) responses into `speechify:<id>` entries for the frontend selector.

Returns:

```json
{
  "voices": [
    {
      "id": "speechify:geffen_32",
      "raw_id": "geffen_32",
      "name": "Geffen",
      "gender": "male",
      "locale": "en-US",
      "type": "shared"
    }
  ]
}

```

### `POST /api/speechify/clone`

Registers an instant voice clone on Speechify (`POST /v1/voices`) from an uploaded Supabase Storage sample URL. Requires a Speechify plan with voice cloning enabled and an eligible egress region; otherwise falls back to `local_kokoro_preset` (OpenVoice V2) if configured.

```json
{
  "name": "My Custom Voice",
  "sample_url": "https://<project>.supabase.co/storage/v1/object/public/voice-samples/samples/voice_123.wav"
}

```

Returns:

```json
{
  "voice_id": "speechify:<cloned_id>",
  "raw_id": "<cloned_id>"
}

```

### `POST /api/tts/download`

Full-file generation. Supports local Kokoro presets, vector blends, OpenVoice V2 URL cloning, and Speechify cloud presets/clones. Applies `pitch_modifier` and `speed_modifier` via `pydub`, uploads the `.wav` output to Supabase Storage (`audio_generation_logs`), and logs metadata to `tts_logs`.

```json
{
  "text": "Text to synthesize (min ~80 chars if voice is an OpenVoice http(s) sample URL)",
  "voice": "af_heart",
  "pitch_modifier": 1.0,
  "speed_modifier": 1.0
}

```

`voice` accepts:

* A Kokoro preset ID: `af_heart`, `am_adam`, `af_bella`, `af_nicole`, `am_michael`, `bf_emma`, `bm_george`
* A Kokoro vector blend: `"af_bella+af_nicole"` (any `+`-joined combination of presets, averaged)
* A fixed celebrity blend: `celebrity_jolie`, `celebrity_Mayor`
* A Speechify cloud voice or clone ID: `"speechify:geffen_32"`, `"speechify:<cloned_id>"`
* An `http(s)://` URL to an uploaded audio sample — triggers OpenVoice V2 zero-shot cloning

Returns: `audio/wav` binary stream, or a JSON `{"detail": "..."}` error body on 4xx/5xx.

### `POST /api/tts/stream`

Chunked raw 24 kHz 16-bit PCM (`audio/x-raw`) streaming.

* For `speechify:*` voices: streams live PCM chunks from Speechify's `/v1/audio/stream` endpoint (with buffered DSP pitch/speed adjustment when modifiers are not `1.0`).
* For Kokoro presets/blends: yields chunked PCM frames directly from the Kokoro generator.
* For `http(s)://` OpenVoice URLs: cloning is not applied on `/stream` — falls back to streaming the neutral base preset.

## Deploying

### Why not Netlify / Cloudflare

Both are static-site / edge-function platforms. Cloudflare Workers run on V8 isolates with no native Python/PyTorch support at all. Netlify Functions are Lambda-based — stateless, short-lived, with package size limits well under what `torch` + `kokoro` + `openvoice` need (several hundred MB before model weights). This backend needs a persistent server process holding loaded models in memory — a "Web Service," not a serverless function.

Deploy the **frontend** (`App.jsx` / Vite build) to Netlify, Cloudflare Pages, or Vercel — all fine for that half. Deploy **this backend** somewhere that runs a long-lived container: Render, Railway, Fly.io, or a plain VPS.

### Docker

```bash
cd local-tts-server
docker build -t currenx-tts-backend .
docker run -p 8000:8000 --env-file ../.env currenx-tts-backend

```

Resource guidance:

* **RAM**: 2GB minimum, 4GB comfortable — torch + loaded Kokoro weights + OpenVoice converter + onnxruntime (via faster-whisper) adds up quickly.
* **Disk**: a few hundred MB (checkpoint + model caches), baked into the image at build time.
* **CPU-only is fine.** No GPU required — this runs on CPU already in local testing.

### Render / Railway

Point either platform at this Dockerfile directly (both support "Deploy from Dockerfile"). Set the same environment variables as the local `.env` (`VITE_SUPABASE_URL`, `VITE_SUPABASE_SERVICE_ROLE_KEY`, `SPEECHIFY_API_KEY`, `SPEECHIFY_MODEL`). No `--reload` in production (already handled — the Dockerfile's `CMD` omits it).

## Scaling considerations (if this grows beyond a single small instance)

* **Concurrency**: Kokoro + OpenVoice inference is CPU-bound and holds the event loop during generation, while Speechify calls are network I/O bound (`requests`). A single Uvicorn worker will serialize CPU-bound requests. For real concurrent load, run multiple worker processes (`uvicorn main:app --workers N`) or move generation into a task queue (Celery/RQ + Redis) so the API responds immediately and clients poll/webhook for completion.
* **Model loading cost**: Kokoro and OpenVoice load once at startup (a few seconds to tens of seconds). Keep the process warm — don't scale-to-zero aggressively, or every cold start re-pays that cost plus the checkpoint being read from disk.
* **GPU**: if local generation speed becomes a bottleneck at scale, both Kokoro and OpenVoice support CUDA. Swapping `device="cpu"` for `device="cuda"` in the `ToneColorConverter` init, and ensuring `torch` is installed with CUDA support, speeds up local cloning specifically (the embedding extraction + conversion steps).
* **Caching**: identical `(text, voice)` pairs currently regenerate from scratch every time. A cache keyed on a hash of the request (checking `tts_logs` / `audio_generation_logs` in Supabase before generating) cuts both redundant CPU compute and Speechify monthly character usage.

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| `ModuleNotFoundError` after any fresh install | Check `conda activate tts-server` / venv is actually active — a new terminal tab always resets to `base` |
| `_ARRAY_API not found` / torch import crash | NumPy 2.x + torch 2.2.2 ABI mismatch (Intel Mac only) — `conda install -c conda-forge "numpy<2"` |
| `[transformers] Disabling PyTorch because PyTorch >= 2.4 is required` | `transformers` version too new for your torch — pin `transformers==4.46.3` on Intel Mac, or use current versions on Linux where torch isn't capped |
| `SPEECHIFY_API_KEY is missing in your .env file` | Key not set in the root `.env` one directory above `local-tts-server/`, or `uvicorn` wasn't restarted after editing `.env` |
| `Speechify voices error` / `'str' object has no attribute 'get'` | Speechify's `/v1/voices` returned a paginated dict wrapper (`items` / `voices` / `data`) instead of a flat list — ensure `list_speechify_voices()` unwraps those keys |
| `403 voice_cloning_unavailable_in_region` on `/api/speechify/clone` | Speechify geo-blocks `/v1/voices` creation based on the server's egress IP — use a US/UK egress route or fall back to local OpenVoice V2 |
| `402` / `403 voice_cloning_not_included` on `/api/speechify/clone` | Speechify's free API tier includes preset TTS only (`simba-*`), not cloud voice cloning — switch the UI cloning backend to **Kokoro + OpenVoice V2 (Local Zero-Shot)** |
| Local OpenVoice clone fails or falls back silently | Check server logs for `[CLONE ENGINE WARNING]` — usually input text is shorter than `MIN_CLONE_AUDIO_SECONDS` (`4.0`s / ~80 chars) |
| Old cloned test audio appearing in the repo | OpenVoice's `se_extractor` cache (`processed/`) — gitignored now, safe to delete |
| `CondaHTTPError: CONNECTION FAILED` | Network hiccup during `conda install` — retry, or check for VPN/firewall interference with `conda.anaconda.org` |
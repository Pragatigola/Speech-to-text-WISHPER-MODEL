<<<<<<< HEAD
# Speech to Text (Hindi + English, real-time, open source)

Python (FastAPI) single-file backend + PostgreSQL + React (Vite) frontend.
Speech-to-text: faster-whisper (open source Whisper, runs locally on CPU). No API key needed.

The browser microphone streams audio to the backend over a WebSocket. The backend shows a live
preview while you speak and the final text when you pause. Hindi stays in Devanagari, English stays
in English, and mixed sentences keep each word in its own language.

## Prerequisites
- Python 3.9 - 3.12 (3.13 may lack wheels for some packages), Node.js 18+, PostgreSQL
- A database named `speechdb` (pgAdmin: right-click Databases -> Create -> Database)

## Setup (Windows PowerShell)
```powershell
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
notepad .env          # check DATABASE_URL password, save

cd ..\frontend
npm install
```

## Run (two terminals)
```powershell
# Terminal 1
cd backend
venv\Scripts\activate
python main.py        # first run downloads the Whisper model (~460 MB for "small")

# Terminal 2
cd frontend
npm run dev
```
Open http://localhost:5173 in Chrome and allow the microphone.
Wait for `Server running on http://localhost:3001` in terminal 1 before speaking.

## Tuning (backend/.env)
- `WHISPER_MODEL=medium` for better Hindi accuracy (slower on CPU).
- `VOICE_RMS=0.02` if background noise is treated as speech (sentences never end).
- `EN_RATIO_THRESHOLD=0.6` to switch to English more easily, `0.9` to switch less easily.

## API
- `GET /api/transcriptions`
- `POST /api/transcriptions` `{ "text": "..." }`
- `PUT /api/transcriptions/{id}` `{ "text": "..." }`
- `DELETE /api/transcriptions/{id}`
- WebSocket `/ws/transcribe` (16 kHz mono PCM16 in; JSON `interim` / `final` / `done` out)

## Deploy
Whisper needs RAM and CPU, so free hosting tiers are usually too small. Use a VM with 2+ GB RAM
(or Hugging Face Spaces / a small cloud VM), build the frontend with `npm run build`, and run
`python backend/main.py`; the backend serves the built frontend. Microphone access needs HTTPS.
=======
# Speech-to-text-WISHPER-MODEL
>>>>>>> cc3ebc2c8e740329e8c78047f6b7d3e92664b050

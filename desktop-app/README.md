# EchoMind Desktop App

This module adds a cross-platform desktop app for EchoMind using Electron.

## Features

- Cinematic UI with animated voice orb
- Real-time orb expansion based on live voice energy/pitch
- Backend transcription (audio is sent to Electron main process, then to OpenAI STT)
- Natural Language Understanding (intent + entities + response) with context-aware chat memory
- Fryday wake-word task engine for local automation
- Local actions: shell commands, open application, type text, open URLs
- Spoken assistant replies (Jarvis/Fryday-style voice feedback)
- Step-by-step spoken choice prompts when multiple execution paths are possible
- Desktop packaging for macOS, Windows, and Linux

## Prerequisites

- Node.js 18+
- npm 9+
- OpenAI API key

## Setup

```bash
cd desktop-app
cp .env.example .env
# add your OPENAI_API_KEY in .env
npm install
npm run start
```

## Build installers

```bash
cd desktop-app
npm run dist
```

Installers are generated under `desktop-app/dist/`.

## Notes

- The default STT model is `whisper-1`.
- The default NLU model is `gpt-4o-mini`.
- The default Fryday planner model is `gpt-4o-mini`.
- You can override model in `.env` using `OPENAI_STT_MODEL`.
- You can override NLU model in `.env` using `OPENAI_NLU_MODEL`.
- You can override task planner model in `.env` using `OPENAI_ACTION_MODEL`.
- Ensure microphone permission is allowed for the app.
- Conversation context is preserved per chat while you stay on Studio Screen.
- Switching to Other Screen clears all chats and context for a fresh session.
- Actions execute only when the transcribed prompt starts with `Fryday` (example: `Fryday open Safari`).
- When Fryday offers options, answer naturally like `option one`, `second option`, `2`, or `cancel`.
- Voice replies use the system speech engine available in Electron/Chromium.

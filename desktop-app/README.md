# EchoMind Desktop App

Electron shell for EchoMind: a chat overlay with a live execution timeline, connected to the
[agent service](../services/agent) over a WebSocket. The agent service holds the OpenAI API key
and does all tool execution; this app just renders the conversation and asks for approval on
sensitive actions.

## Features

- Dark chat overlay with a message transcript and input box
- Execution timeline showing each tool call as it starts, needs approval, or finishes (✓/✗)
- Approve/deny buttons for tool calls the policy engine flags as sensitive
- System tray icon (show/hide, quit) and a global shortcut to toggle the window
- Auto-reconnects to the agent service if it's not running yet or drops
- Push-to-talk: hold the mic button (or hold Space when the chat input isn't focused) to record,
  release to transcribe and send
- Optional spoken replies (toggle "Voice replies"), with microphone/speaker device selection

## Prerequisites

- Node.js 18+
- npm 9+
- The agent service running locally (see [services/agent](../services/agent)) — its own `.env`
  needs an `OPENAI_API_KEY`, not this app's

## Setup

```bash
cd desktop-app
cp .env.example .env
npm install
npm start
```

`.env` only needs to change if the agent service isn't running on the default
`ws://127.0.0.1:8765/ws`.

## Build installers

```bash
cd desktop-app
npm run dist
```

Installers are generated under `desktop-app/dist/`.

## Notes

- If the agent service isn't reachable, the header shows "Reconnecting…" and retries every few
  seconds — no need to restart the desktop app once the backend comes up.
- The first push-to-talk recording or spoken reply triggers a one-time local model download on
  the agent service (faster-whisper + a Piper voice) — expect a short delay the very first time.
- Microphone access needs OS-level permission the first time it's used; device labels in the
  dropdowns only populate with friendly names after that permission is granted.
- No wake word yet (push-to-talk only), no streaming partial transcripts, and speech isn't
  interruptible mid-reply. See the root [README](../README.md) for the phase roadmap.

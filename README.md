# 🎙️ EchoMind – Your Intelligent Voice Assistant

> **EchoMind** is an advanced personal voice assistant that combines Natural Language Processing, Deep Learning, and modern Web Technologies to create a human-like interactive experience. Unlike conventional assistants, EchoMind emphasizes *context understanding*, *smart memory*, and the ability to *execute complex tasks* using simple voice commands.

![EchoMind Banner](/assets/Banner.jpg)

---

## 🚀 Features

- 🎤 Voice-to-Text with Whisper (STT)
- 🧠 Natural Language Understanding (NLU)
- 🔁 Conversational Memory & Context Awareness
- 🛠️ Task Execution & Automation (APIs, Scripts, Smart Devices)
- 🗣️ Human-like Speech Response (TTS)
- 🖥️ Web Interface & Backend API
- 📦 Containerized with Docker for smooth deployment

---

## 🏗️ Architecture

EchoMind is a personal computing platform, not just a chatbot: Electron desktop shell → Agent Orchestrator → typed Tool Registry → Policy/Permission Engine → OS tools, with every action logged. See [FUTURE_GOALS.md](./FUTURE_GOALS.md) and the phase status below for where things stand.

```
Electron desktop app  →  FastAPI agent service  →  Tool Registry  →  Policy Engine  →  OS
   (desktop-app/)          (services/agent/)      (typed tools,       (risk levels,
                                                     no raw shell)      approvals, audit log)
```

### Phase status

- ✅ **Phase 1 — Text-based desktop MVP**: Electron chat overlay + execution timeline, FastAPI agent service with a provider-agnostic `ModelProvider` (OpenAI implementation), a typed tool registry (filesystem search/read, process list, system info, application open, terminal run), a risk-tiered policy engine with approval gating, and a JSONL audit log.
- ✅ **Phase 2 — Developer assistant**: Git (status/diff/branch/stage/commit/restore), Docker (list/logs/compose up/down), project detection + install/test/build/start, code search, VS Code integration.
- ✅ **Phase 3 — Reliable Windows/Linux system control**: an `OperatingSystemAdapter` behind Windows/Linux implementations for volume, clipboard, notifications, window list/focus/close, screenshots, Wi-Fi listing, and package manager install/list (winget/choco/apt/dnf/pacman/zypper/flatpak).
- ✅ **Phase 4 — Voice interaction**: push-to-talk recording, local speech-to-text (faster-whisper) and text-to-speech (Piper) via the agent service's `/transcribe` and `/speak` endpoints, mic/speaker device selection. Wake word, streaming partial transcripts, and barge-in interruption are deferred, per the roadmap's own "start with push-to-talk" guidance.
- ✅ **Phase 5 — Screen-aware assistant**: element-based desktop UI automation on Windows (`application.read_accessibility_tree`/`click_element`/`enter_text`/`send_shortcut`, via `uiautomation`/Win32 UI Automation — never screen coordinates), OCR as an explicit fallback (`system.read_screen_text`, via Windows' built-in OCR), and cross-platform browser automation (`browser.navigate`/`read_page`/`click`/`fill`, via Playwright, using accessible role/text locators rather than coordinates). Desktop automation is Windows-only for now — Linux's equivalent (AT-SPI) needs bindings that can't be verified without a Linux GUI session, unlike this phase's other Linux-facing work.
- ✅ **Phase 6 — Multi-step workflows**: a `langgraph` `StateGraph` matching the roadmap's own example diagram exactly (`workflow.start_project`: inspect → detect → install-if-needed-with-approval → start → verify health), with retries on the install step and a real SQLite checkpointer (`services/agent/data/workflows.db`) so a workflow paused at an approval gate survives a service restart. `workflow.cancel`/`workflow.list_pending` and a lightweight scheduler (`schedule.create_workflow_run`, APScheduler) round it out. Also fixed a critical pre-existing bug found while building this: the WebSocket loop used to await each chat turn inline, which meant an approval response could never actually be delivered while a tool call was waiting on it — every risk ≥ 2 approval since Phase 1 was silently unresolvable through the real UI until this fix.
- ✅ **Phase 7 — Personalization**: structured preferences (`memory.set_preference`/`get_preferences`, auto-injected into every turn's system prompt so they're actually felt, not just stored), local semantic memory doubling as per-project memory (`memory.remember`/`recall`, real local embeddings via `fastembed` + `sqlite-vec` — no cloud calls, no `torch`), user-created routines (`routine.save`/`list`/`delete`/`run`, each step gated by its own real approval like calling it directly would), and repeated-pattern detection over the existing audit log (`routine.detect_candidates`, matching the roadmap's own "you've opened this same group of apps every weekday morning" example). "Skill/plugin marketplace" is scoped down to local routines only — no remote discovery/sharing infrastructure exists or was in scope here.
- ✅ **Phase 8 — Smart-home integration**: `smarthome.list_devices`/`get_state`/`call_service` talk to Home Assistant's REST API (`GET /api/states`, `POST /api/services/<domain>/<service>`) — per the roadmap's explicit instruction, EchoMind doesn't build its own device ecosystem, it stays the reasoning/conversation layer and lets Home Assistant remain the device-control layer. Security-sensitive domains (`lock`, `alarm_control_panel`, `camera`, `cover`) always require approval regardless of the specific service, even if a tool's static risk config says otherwise — matching the roadmap's own Level 3 examples ("unlock doors", "control security devices"). No Home Assistant instance was reachable to verify this against real hardware; the client is built and tested against HA's documented REST contract via a mock transport, same honesty as Phase 3/5's Linux-only gaps — **this needs the user's own Home Assistant instance to confirm end-to-end.**

This completes the original 8-phase roadmap.

### Post-roadmap

- ✅ **Developer workspaces**: named bundles (`workspace.save`/`list`/`get`/`delete`/`start`) that remember a project's start-up steps, description, and associated project paths, then launch everything in order with one command — "start my CareerOS workspace" runs the database, backend, and editor in sequence. Built entirely as composition: execution reuses the same per-step approval-gated replay as Phase 7's routines (`_execute_step_sequence`, shared by both), and "documentation"/"common failures" aren't new storage — `workspace.start` auto-recalls a couple of relevant semantic-memory notes (Phase 7) tagged to the workspace's project paths and surfaces them in its result.

### Running it locally

```bash
# Agent service (Python)
cd services/agent
python -m venv .venv
.venv/Scripts/activate   # .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
playwright install chromium   # one-time, needed for the browser.* tools
cp .env.example .env     # add your OPENAI_API_KEY
uvicorn app.main:app --host 127.0.0.1 --port 8765

# Desktop app (Electron), in a second terminal
cd desktop-app
npm install
npm start
```

Or start both together with `scripts/dev.ps1` (Windows) / `scripts/dev.sh` (macOS/Linux).

The first push-to-talk or voice-reply request downloads a faster-whisper model (~145MB, cached in the standard Hugging Face cache) and a Piper voice (~60MB, cached under `services/agent/data/voices/`) — both fully local afterward, no cloud STT/TTS calls.

---

## 📚 Datasets & References

### 📦 Datasets
- [CLINC150](https://github.com/clinc/oos-eval) – Intent classification
- [SNIPS NLU](https://github.com/snipsco/nlu-benchmark)
- [Common Voice](https://commonvoice.mozilla.org/)
- [LibriSpeech](https://www.openslr.org/12)

### 📘 Resources
- [Whisper Paper](https://cdn.openai.com/papers/whisper.pdf)
- [HuggingFace Transformers](https://huggingface.co/transformers/)
- [LangChain Docs](https://docs.langchain.com/)
- [Coqui TTS](https://tts.readthedocs.io/en/latest/)
- [Rasa NLU](https://rasa.com/docs/)

---

## 🛠️ Getting Started

```bash
git clone https://github.com/keshav-019/echomind.git
cd echomind
```

Then follow "Running it locally" above to start the agent service and desktop app.

---

## 🖥️ EchoMind Desktop (Electron)

[`desktop-app/`](./desktop-app) is the Electron shell: a chat overlay with a live execution timeline, backed by the agent service over a WebSocket connection. It runs from the system tray and can be toggled with a global shortcut (`Ctrl+Shift+E` by default).

### Build Installers (macOS / Windows / Linux)

```bash
cd desktop-app
npm run dist
```

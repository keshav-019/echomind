const chatTranscript = document.getElementById('chat-transcript');
const chatForm = document.getElementById('chat-form');
const chatInput = document.getElementById('chat-input');
const sendButton = document.getElementById('send-button');
const timelineList = document.getElementById('timeline-list');
const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');
const micButton = document.getElementById('mic-button');
const micStatus = document.getElementById('mic-status');
const micSelect = document.getElementById('mic-select');
const speakerSelect = document.getElementById('speaker-select');
const voiceRepliesToggle = document.getElementById('voice-replies-toggle');
const ttsAudio = document.getElementById('tts-audio');

const RISK_LABELS = ['Read-only', 'Reversible', 'Sensitive', 'Destructive'];
const timelineEntries = new Map();

function appendMessage(role, text) {
  const bubble = document.createElement('div');
  bubble.className = `chat-bubble chat-bubble--${role}`;
  bubble.textContent = text;
  chatTranscript.appendChild(bubble);
  chatTranscript.scrollTop = chatTranscript.scrollHeight;
}

function clearTimelineEmptyState() {
  const empty = timelineList.querySelector('.timeline-empty');
  if (empty) {
    empty.remove();
  }
}

function riskLabel(risk) {
  return RISK_LABELS[risk] || 'Unknown';
}

function formatArguments(args) {
  try {
    return JSON.stringify(args);
  } catch (_error) {
    return '';
  }
}

function upsertTimelineEntry(callId) {
  const existing = timelineEntries.get(callId);
  if (existing) {
    return existing;
  }

  clearTimelineEmptyState();

  const el = document.createElement('div');
  el.className = 'timeline-entry';
  el.innerHTML = `
    <div class="timeline-entry-header">
      <span class="timeline-icon" data-role="icon">&hellip;</span>
      <span class="timeline-tool" data-role="tool"></span>
      <span class="timeline-risk" data-role="risk"></span>
    </div>
    <div class="timeline-args" data-role="args"></div>
    <div class="timeline-output" data-role="output"></div>
    <div class="timeline-approval" data-role="approval" hidden>
      <button type="button" class="action secondary" data-role="approve">Approve</button>
      <button type="button" class="action secondary" data-role="deny">Deny</button>
    </div>
  `;
  timelineList.appendChild(el);
  timelineList.scrollTop = timelineList.scrollHeight;

  const entry = { el };
  timelineEntries.set(callId, entry);
  return entry;
}

function handleToolCallStarted(payload) {
  const entry = upsertTimelineEntry(payload.call_id);
  entry.el.querySelector('[data-role="tool"]').textContent = payload.tool;
  entry.el.querySelector('[data-role="risk"]').textContent = riskLabel(payload.risk);
  entry.el.querySelector('[data-role="risk"]').dataset.risk = String(payload.risk);
  entry.el.querySelector('[data-role="args"]').textContent = formatArguments(payload.arguments);
}

function handleApprovalRequired(payload) {
  const entry = upsertTimelineEntry(payload.call_id);
  entry.el.querySelector('[data-role="icon"]').textContent = '?';
  entry.el.classList.add('timeline-entry--pending');

  const approvalRow = entry.el.querySelector('[data-role="approval"]');
  approvalRow.hidden = false;

  const approveButton = approvalRow.querySelector('[data-role="approve"]');
  const denyButton = approvalRow.querySelector('[data-role="deny"]');

  const respond = async (approved) => {
    approveButton.disabled = true;
    denyButton.disabled = true;
    approvalRow.hidden = true;
    try {
      await window.echoMind.respondApproval(payload.call_id, approved);
    } catch (error) {
      appendMessage('system', error.message || 'Failed to send approval response.');
    }
  };

  approveButton.onclick = () => respond(true);
  denyButton.onclick = () => respond(false);
}

function handleToolCallResult(payload) {
  const entry = upsertTimelineEntry(payload.call_id);
  entry.el.classList.remove('timeline-entry--pending');
  entry.el.classList.toggle('timeline-entry--failed', !payload.success);
  entry.el.querySelector('[data-role="icon"]').textContent = payload.success ? '✓' : '✗';
  entry.el.querySelector('[data-role="output"]').textContent = payload.output || '';
  entry.el.querySelector('[data-role="approval"]').hidden = true;
}

function handleAgentEvent(event) {
  switch (event.type) {
    case 'assistant_message':
      appendMessage('assistant', event.payload.text);
      if (voiceRepliesToggle.checked && event.payload.text) {
        playTtsAudio(event.payload.text);
      }
      break;
    case 'tool_call_started':
      handleToolCallStarted(event.payload);
      break;
    case 'approval_required':
      handleApprovalRequired(event.payload);
      break;
    case 'tool_call_result':
      handleToolCallResult(event.payload);
      break;
    case 'error':
      appendMessage('system', event.payload.message || 'Something went wrong.');
      sendButton.disabled = false;
      break;
    case 'done':
      sendButton.disabled = false;
      break;
    default:
      break;
  }
}

window.echoMind.onEvent(handleAgentEvent);

window.echoMind.onConnectionStatus(({ connected }) => {
  statusDot.classList.toggle('status-dot--online', connected);
  statusText.textContent = connected ? 'Connected' : 'Reconnecting…';
});

async function submitUserText(text) {
  const trimmed = text.trim();
  if (!trimmed) {
    return;
  }

  appendMessage('user', trimmed);
  sendButton.disabled = true;

  try {
    await window.echoMind.sendMessage(trimmed);
  } catch (error) {
    appendMessage('system', error.message || 'Failed to send message.');
    sendButton.disabled = false;
  }
}

chatForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const text = chatInput.value;
  chatInput.value = '';
  await submitUserText(text);
});

chatInput.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

// --- Push-to-talk ---------------------------------------------------------

let mediaRecorder = null;
let recordedChunks = [];
let activeStream = null;
let isRecording = false;

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => resolve(String(reader.result).split(',')[1] || '');
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

async function populateDeviceLists() {
  if (!navigator.mediaDevices?.enumerateDevices) {
    return;
  }

  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const mics = devices.filter((device) => device.kind === 'audioinput');
    const speakers = devices.filter((device) => device.kind === 'audiooutput');

    micSelect.innerHTML = mics
      .map((device, index) => `<option value="${device.deviceId}">${device.label || `Microphone ${index + 1}`}</option>`)
      .join('');
    speakerSelect.innerHTML = speakers
      .map((device, index) => `<option value="${device.deviceId}">${device.label || `Speaker ${index + 1}`}</option>`)
      .join('');
  } catch (_error) {
    // Device enumeration can fail before mic permission is granted; not fatal.
  }
}

populateDeviceLists();
navigator.mediaDevices?.addEventListener?.('devicechange', populateDeviceLists);

async function startRecording() {
  if (isRecording) {
    return;
  }

  try {
    const constraints = { audio: micSelect.value ? { deviceId: { exact: micSelect.value } } : true };
    activeStream = await navigator.mediaDevices.getUserMedia(constraints);
  } catch (_error) {
    micStatus.textContent = 'Microphone unavailable.';
    return;
  }

  recordedChunks = [];
  mediaRecorder = new MediaRecorder(activeStream);
  mediaRecorder.ondataavailable = (event) => {
    if (event.data.size > 0) {
      recordedChunks.push(event.data);
    }
  };
  mediaRecorder.onstop = handleRecordingStopped;
  mediaRecorder.start();

  isRecording = true;
  micButton.classList.add('mic-button--recording');
  micStatus.textContent = 'Listening…';
}

function stopRecording() {
  if (!isRecording || !mediaRecorder) {
    return;
  }

  isRecording = false;
  micButton.classList.remove('mic-button--recording');
  mediaRecorder.stop();
  activeStream?.getTracks().forEach((track) => track.stop());
}

async function handleRecordingStopped() {
  const mimeType = mediaRecorder.mimeType || 'audio/webm';
  const blob = new Blob(recordedChunks, { type: mimeType });
  recordedChunks = [];

  if (blob.size === 0) {
    micStatus.textContent = '';
    return;
  }

  micStatus.textContent = 'Transcribing…';
  try {
    const audioBase64 = await blobToBase64(blob);
    const { text } = await window.echoMind.transcribeAudio(audioBase64, mimeType);
    micStatus.textContent = '';
    if (text) {
      await submitUserText(text);
    }
  } catch (error) {
    micStatus.textContent = '';
    appendMessage('system', error.message || 'Voice transcription failed.');
  }
}

micButton.addEventListener('mousedown', startRecording);
micButton.addEventListener('mouseup', stopRecording);
micButton.addEventListener('mouseleave', () => {
  if (isRecording) {
    stopRecording();
  }
});

document.addEventListener('keydown', (event) => {
  if (event.code === 'Space' && document.activeElement !== chatInput && !event.repeat) {
    event.preventDefault();
    startRecording();
  }
});

document.addEventListener('keyup', (event) => {
  if (event.code === 'Space' && document.activeElement !== chatInput) {
    stopRecording();
  }
});

// --- Text-to-speech playback ----------------------------------------------

async function playTtsAudio(text) {
  try {
    const { audioBase64 } = await window.echoMind.speakText(text);
    ttsAudio.src = `data:audio/wav;base64,${audioBase64}`;
    if (speakerSelect.value && typeof ttsAudio.setSinkId === 'function') {
      await ttsAudio.setSinkId(speakerSelect.value);
    }
    await ttsAudio.play();
  } catch (_error) {
    // Best-effort: a playback failure shouldn't interrupt the chat.
  }
}

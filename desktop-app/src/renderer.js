const chatTranscript = document.getElementById('chat-transcript');
const chatForm = document.getElementById('chat-form');
const chatInput = document.getElementById('chat-input');
const sendButton = document.getElementById('send-button');
const timelineList = document.getElementById('timeline-list');
const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');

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

chatForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  const text = chatInput.value.trim();
  if (!text) {
    return;
  }

  appendMessage('user', text);
  chatInput.value = '';
  sendButton.disabled = true;

  try {
    await window.echoMind.sendMessage(text);
  } catch (error) {
    appendMessage('system', error.message || 'Failed to send message.');
    sendButton.disabled = false;
  }
});

chatInput.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

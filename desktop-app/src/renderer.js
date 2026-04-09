const startBtn = document.getElementById('start-btn');
const stopBtn = document.getElementById('stop-btn');
const statusEl = document.getElementById('status');
const transcriptEl = document.getElementById('transcript');
const soundStateEl = document.getElementById('sound-state');
const orbEl = document.getElementById('voice-orb');
const intentEl = document.getElementById('intent');
const entitiesEl = document.getElementById('entities');
const assistantReplyEl = document.getElementById('assistant-reply');
const wakeStatusEl = document.getElementById('wake-status');
const taskStateEl = document.getElementById('task-state');
const executionLogEl = document.getElementById('execution-log');
const voiceReplyStatusEl = document.getElementById('voice-reply-status');
const chatListEl = document.getElementById('chat-list');
const newChatBtn = document.getElementById('new-chat-btn');
const studioScreenBtn = document.getElementById('studio-screen-btn');
const otherScreenBtn = document.getElementById('other-screen-btn');
const studioScreen = document.getElementById('studio-screen');
const otherScreen = document.getElementById('other-screen');

let mediaRecorder;
let audioChunks = [];
let stream;
let audioContext;
let analyser;
let source;
let rafId;

let chats = [];
let activeChatId = null;
let nextChatId = 1;

const speechSupported =
  typeof window !== 'undefined' &&
  typeof window.speechSynthesis !== 'undefined' &&
  typeof window.SpeechSynthesisUtterance !== 'undefined';

let preferredVoice = null;

function setStatus(message) {
  statusEl.textContent = message;
}

function setVoiceStatusLabel(message) {
  voiceReplyStatusEl.textContent = message;
}

function setExecutionLog(content) {
  executionLogEl.textContent = content;
}

function base64FromBlob(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const result = reader.result;
      const base64 = result.split(',')[1];
      resolve(base64);
    };
    reader.onerror = reject;
    reader.readAsDataURL(blob);
  });
}

function resetVisualizer() {
  orbEl.style.setProperty('--orb-scale', '1');
  soundStateEl.textContent = 'Mic idle';
}

function clearTurnPanel() {
  transcriptEl.textContent = 'Your transcription will appear here.';
  intentEl.textContent = '-';
  entitiesEl.textContent = '-';
  assistantReplyEl.textContent = '-';
  wakeStatusEl.textContent = 'Say: Fryday ...';
  taskStateEl.textContent = 'Idle';
  setExecutionLog('No actions executed in this chat.');
}

function ensureVoiceSetup() {
  if (!speechSupported) {
    setVoiceStatusLabel('Not available in this environment');
    return;
  }

  const voices = window.speechSynthesis.getVoices();
  if (!voices || voices.length === 0) {
    setVoiceStatusLabel('Available (loading voices...)');
    return;
  }

  preferredVoice =
    voices.find((voice) => /en[-_](us|in|gb)/i.test(voice.lang)) ||
    voices.find((voice) => /en/i.test(voice.lang)) ||
    voices[0] ||
    null;

  const voiceName = preferredVoice ? preferredVoice.name : 'Default';
  setVoiceStatusLabel(`On (${voiceName})`);
}

function speak(text, options = {}) {
  if (!speechSupported || typeof text !== 'string' || !text.trim()) {
    return;
  }

  const shouldInterrupt = options.interrupt !== false;
  if (shouldInterrupt) {
    window.speechSynthesis.cancel();
  }

  const utterance = new window.SpeechSynthesisUtterance(text.trim());
  utterance.rate = 1;
  utterance.pitch = 1;

  if (preferredVoice) {
    utterance.voice = preferredVoice;
  }

  window.speechSynthesis.speak(utterance);
}

function formatExecutionResults(results) {
  if (!Array.isArray(results) || results.length === 0) {
    return 'No actions executed in this turn.';
  }

  return results
    .map(
      (result) =>
        `#${result.index} ${result.type} ${result.success ? 'OK' : 'FAILED'}\nAction: ${result.action}\nOutput: ${result.output || '-'}`
    )
    .join('\n\n');
}

function formatChoiceOptions(options) {
  if (!Array.isArray(options) || options.length === 0) {
    return 'No options available.';
  }

  return options
    .map((option, index) => {
      const count = Array.isArray(option.actions) ? option.actions.length : 0;
      return `Option ${index + 1}: ${option.label} (${count} action${count === 1 ? '' : 's'})`;
    })
    .join('\n');
}

function buildSpokenChoicePrompt(options) {
  if (!Array.isArray(options) || options.length === 0) {
    return 'Please tell me what to do next.';
  }

  const optionText = options
    .map((option, index) => `option ${index + 1} for ${option.label}`)
    .join(', ');

  return `I found ${options.length} choices. Say ${optionText}.`;
}

function resolveChoiceSelection(text, optionCount) {
  const lower = String(text || '').toLowerCase();

  if (/\b(cancel|stop|never mind|nevermind|skip)\b/i.test(lower)) {
    return { kind: 'cancel' };
  }

  const digitMatch = lower.match(/\b(?:option\s*)?(\d+)\b/);
  if (digitMatch) {
    const value = Number.parseInt(digitMatch[1], 10);
    if (Number.isInteger(value) && value >= 1 && value <= optionCount) {
      return { kind: 'select', index: value - 1 };
    }
  }

  const words = ['one', 'two', 'three', 'four'];
  const ordinals = ['first', 'second', 'third', 'fourth'];
  for (let i = 0; i < optionCount && i < words.length; i += 1) {
    if (lower.includes(words[i]) || lower.includes(ordinals[i])) {
      return { kind: 'select', index: i };
    }
  }

  return { kind: 'unknown' };
}

function getActiveChat() {
  return chats.find((chat) => chat.id === activeChatId) || null;
}

function renderActiveChatTurn() {
  const activeChat = getActiveChat();
  if (!activeChat || activeChat.turns.length === 0) {
    clearTurnPanel();

    if (activeChat && activeChat.pendingChoice) {
      wakeStatusEl.textContent = 'Detected';
      taskStateEl.textContent = 'Awaiting your voice choice';
      setExecutionLog(formatChoiceOptions(activeChat.pendingChoice.options));
    }

    return;
  }

  const lastTurn = activeChat.turns[activeChat.turns.length - 1];
  transcriptEl.textContent = lastTurn.user || '-';
  intentEl.textContent = lastTurn.intent || '-';
  entitiesEl.textContent = Array.isArray(lastTurn.entities) && lastTurn.entities.length
    ? lastTurn.entities.map((item) => `${item.name}: ${item.value}`).join(', ')
    : '-';
  assistantReplyEl.textContent = lastTurn.assistantReply || '-';
  wakeStatusEl.textContent = lastTurn.wakeWordDetected ? 'Detected' : 'Not detected';
  taskStateEl.textContent = lastTurn.taskSummary || 'Idle';
  setExecutionLog(lastTurn.executionLog || 'No actions executed in this turn.');

  if (activeChat.pendingChoice) {
    wakeStatusEl.textContent = 'Detected';
    taskStateEl.textContent = 'Awaiting your voice choice';
    setExecutionLog(formatChoiceOptions(activeChat.pendingChoice.options));
  }
}

function createChat() {
  const id = nextChatId;
  nextChatId += 1;

  chats.push({
    id,
    title: `Chat ${id}`,
    turns: [],
    pendingChoice: null
  });

  activeChatId = id;
  renderChatList();
  clearTurnPanel();
}

function resetSessionState() {
  if (mediaRecorder && mediaRecorder.state === 'recording') {
    mediaRecorder.stop();
  }

  stopAudioGraph();
  stopStreamTracks();
  resetVisualizer();
  startBtn.disabled = false;
  stopBtn.disabled = true;

  chats = [];
  activeChatId = null;
  nextChatId = 1;
  chatListEl.innerHTML = '';
  clearTurnPanel();
  setStatus('Session reset');

  if (speechSupported) {
    window.speechSynthesis.cancel();
  }
}

function renderChatList() {
  chatListEl.innerHTML = '';

  chats.forEach((chat) => {
    const btn = document.createElement('button');
    btn.className = `chat-item ${chat.id === activeChatId ? 'active' : ''}`;
    btn.type = 'button';

    const lastTurn = chat.turns[chat.turns.length - 1];
    const preview = lastTurn
      ? lastTurn.user.slice(0, 38)
      : chat.pendingChoice
      ? 'Awaiting choice'
      : 'No turns yet';

    btn.textContent = `${chat.title} - ${preview}`;

    btn.addEventListener('click', () => {
      activeChatId = chat.id;
      renderChatList();
      renderActiveChatTurn();
    });

    chatListEl.appendChild(btn);
  });
}

function animateOrb() {
  if (!analyser) {
    return;
  }

  const freqData = new Uint8Array(analyser.frequencyBinCount);
  analyser.getByteFrequencyData(freqData);

  let energy = 0;
  let maxVal = 0;
  let maxIndex = 0;

  for (let i = 0; i < freqData.length; i += 1) {
    energy += freqData[i];
    if (freqData[i] > maxVal) {
      maxVal = freqData[i];
      maxIndex = i;
    }
  }

  const normalizedEnergy = energy / (freqData.length * 255);
  const normalizedPitch = maxIndex / freqData.length;

  const visualScale = 1 + normalizedEnergy * 1.3 + normalizedPitch * 0.5;
  orbEl.style.setProperty('--orb-scale', visualScale.toFixed(2));
  soundStateEl.textContent = `Live input | Energy ${Math.round(normalizedEnergy * 100)}%`;

  rafId = requestAnimationFrame(animateOrb);
}

function stopAudioGraph() {
  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = null;
  }

  if (source) {
    source.disconnect();
    source = null;
  }

  if (analyser) {
    analyser.disconnect();
    analyser = null;
  }

  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }
}

function stopStreamTracks() {
  if (stream) {
    stream.getTracks().forEach((track) => track.stop());
    stream = null;
  }
}

function switchScreen(target) {
  const goStudio = target === 'studio';

  studioScreen.classList.toggle('active', goStudio);
  otherScreen.classList.toggle('active', !goStudio);
  studioScreenBtn.classList.toggle('active', goStudio);
  otherScreenBtn.classList.toggle('active', !goStudio);

  if (!goStudio) {
    resetSessionState();
  } else if (!getActiveChat()) {
    createChat();
    setStatus('Fresh session started');
  }
}

newChatBtn.addEventListener('click', () => {
  createChat();
  setStatus('New chat created');
  speak('New chat created. Ready for your next command.');
});

studioScreenBtn.addEventListener('click', () => {
  switchScreen('studio');
});

otherScreenBtn.addEventListener('click', () => {
  switchScreen('other');
});

startBtn.addEventListener('click', async () => {
  try {
    if (!getActiveChat()) {
      createChat();
    }

    setStatus('Requesting microphone...');

    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioChunks = [];

    audioContext = new AudioContext();
    source = audioContext.createMediaStreamSource(stream);
    analyser = audioContext.createAnalyser();
    analyser.fftSize = 2048;
    source.connect(analyser);

    const preferredType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
      ? 'audio/webm;codecs=opus'
      : 'audio/webm';

    mediaRecorder = new MediaRecorder(stream, { mimeType: preferredType });

    mediaRecorder.ondataavailable = (event) => {
      if (event.data.size > 0) {
        audioChunks.push(event.data);
      }
    };

    mediaRecorder.start();
    animateOrb();

    startBtn.disabled = true;
    stopBtn.disabled = false;
    setStatus('Listening...');
    soundStateEl.textContent = 'Capturing voice';
  } catch (error) {
    setStatus(`Mic error: ${error.message}`);
  }
});

stopBtn.addEventListener('click', async () => {
  if (!mediaRecorder || mediaRecorder.state !== 'recording') {
    return;
  }

  startBtn.disabled = false;
  stopBtn.disabled = true;
  setStatus('Finalizing audio...');

  mediaRecorder.onstop = async () => {
    try {
      stopAudioGraph();
      stopStreamTracks();
      resetVisualizer();

      const mimeType = audioChunks[0]?.type || mediaRecorder.mimeType || 'audio/webm';
      const blob = new Blob(audioChunks, { type: mimeType });

      if (!blob.size) {
        setStatus('No audio captured. Try again.');
        wakeStatusEl.textContent = 'Not detected';
        taskStateEl.textContent = 'Idle';
        setExecutionLog('No actions executed because no speech was captured.');
        speak('I did not catch any audio. Please try again.');
        return;
      }

      setStatus('Transcribing in backend...');
      const audioBase64 = await base64FromBlob(blob);
      const sttResult = await window.echoMind.transcribeAudio({ audioBase64, mimeType });
      const userText = sttResult.text || '';

      transcriptEl.textContent = userText || '[No speech recognized]';

      if (!userText.trim()) {
        wakeStatusEl.textContent = 'Not detected';
        taskStateEl.textContent = 'Idle';
        setExecutionLog('No actions executed because no speech was recognized.');
        setStatus('No speech recognized');
        speak('I heard silence. Please repeat your command.');
        return;
      }

      const activeChat = getActiveChat();
      if (!activeChat) {
        setStatus('No active chat.');
        speak('There is no active chat right now.');
        return;
      }

      const historyForNlu = activeChat.turns.flatMap((turn) => [
        { role: 'user', content: turn.user },
        { role: 'assistant', content: turn.assistantReply }
      ]);

      setStatus('Running NLU with session context...');
      const nlu = await window.echoMind.analyzeConversation({
        userText,
        history: historyForNlu
      });

      intentEl.textContent = nlu.intent || '-';
      const entityText = Array.isArray(nlu.entities) && nlu.entities.length
        ? nlu.entities.map((item) => `${item.name}: ${item.value}`).join(', ')
        : '-';
      entitiesEl.textContent = entityText;

      let assistantReply = nlu.assistantReply || '-';
      let wakeWordDetected = false;
      let taskSummary = 'Idle (waiting for wake word)';
      let executionLog = 'No actions executed. Say "Fryday" at the start of your prompt.';
      let plannedActions = [];

      try {
        if (activeChat.pendingChoice && Array.isArray(activeChat.pendingChoice.options)) {
          wakeWordDetected = true;
          setStatus('Resolving your choice...');

          const selection = resolveChoiceSelection(userText, activeChat.pendingChoice.options.length);

          if (selection.kind === 'cancel') {
            assistantReply = 'Task plan cancelled. Say Fryday when you want me to run something else.';
            taskSummary = 'Pending choice cancelled';
            executionLog = 'You cancelled the pending Fryday options.';
            activeChat.pendingChoice = null;
          } else if (selection.kind === 'select') {
            const chosen = activeChat.pendingChoice.options[selection.index];
            plannedActions = Array.isArray(chosen.actions) ? chosen.actions : [];

            if (plannedActions.length > 0) {
              setStatus('Executing selected Fryday option...');
              const execResult = await window.echoMind.executeSystemActions({
                actions: plannedActions
              });

              assistantReply = `Executing option ${selection.index + 1}: ${chosen.label}. Completed ${execResult.successCount} out of ${execResult.results.length} action(s).`;
              taskSummary = `Executed ${execResult.successCount}/${execResult.results.length} action(s)`;
              executionLog = `Selected Option ${selection.index + 1}: ${chosen.label}\n\n${formatExecutionResults(execResult.results)}`;
            } else {
              assistantReply = `Option ${selection.index + 1} had no executable actions.`;
              taskSummary = 'No executable actions in selected option';
              executionLog = `Selected Option ${selection.index + 1}: ${chosen.label}\nNo actions were available.`;
            }

            activeChat.pendingChoice = null;
          } else {
            const promptText = buildSpokenChoicePrompt(activeChat.pendingChoice.options);
            assistantReply = `I still need your choice. ${promptText}`;
            taskSummary = 'Awaiting your voice choice';
            executionLog = formatChoiceOptions(activeChat.pendingChoice.options);
          }
        } else {
          setStatus('Checking Fryday trigger...');
          const taskPlan = await window.echoMind.planSystemActions({
            userText,
            history: historyForNlu
          });

          wakeWordDetected = Boolean(taskPlan.wakeWordDetected);

          if (wakeWordDetected && taskPlan.clarifyNeeded && Array.isArray(taskPlan.options) && taskPlan.options.length > 1) {
            activeChat.pendingChoice = {
              options: taskPlan.options,
              prompt: taskPlan.assistantReply || ''
            };

            const promptText = buildSpokenChoicePrompt(taskPlan.options);
            assistantReply = `${taskPlan.assistantReply || 'I found multiple ways to do this.'} ${promptText}`;
            taskSummary = 'Awaiting your voice choice';
            executionLog = formatChoiceOptions(taskPlan.options);
          } else {
            plannedActions = Array.isArray(taskPlan.actions) ? taskPlan.actions : [];

            if (wakeWordDetected && plannedActions.length > 0) {
              setStatus('Executing Fryday actions...');
              const execResult = await window.echoMind.executeSystemActions({
                actions: plannedActions
              });

              assistantReply = taskPlan.assistantReply || assistantReply;
              taskSummary = `Executed ${execResult.successCount}/${execResult.results.length} action(s)`;
              executionLog = formatExecutionResults(execResult.results);
              activeChat.pendingChoice = null;
            } else if (wakeWordDetected) {
              assistantReply = taskPlan.assistantReply || assistantReply;
              taskSummary = 'Triggered, but no executable actions were planned';
              executionLog = 'Wake word detected, but the planner returned zero executable actions.';
              activeChat.pendingChoice = null;
            } else {
              activeChat.pendingChoice = null;
            }
          }
        }
      } catch (taskError) {
        taskSummary = 'Task execution error';
        executionLog = taskError.message || 'Task planning/execution failed.';
      }

      assistantReplyEl.textContent = assistantReply;
      wakeStatusEl.textContent = wakeWordDetected ? 'Detected' : 'Not detected';
      taskStateEl.textContent = taskSummary;
      setExecutionLog(executionLog);
      speak(assistantReply);

      activeChat.turns.push({
        user: userText,
        intent: nlu.intent || 'unknown',
        entities: Array.isArray(nlu.entities) ? nlu.entities : [],
        contextSummary: nlu.contextSummary || '',
        assistantReply,
        wakeWordDetected,
        taskSummary,
        executionLog,
        actions: plannedActions
      });

      renderChatList();
      renderActiveChatTurn();
      setStatus('Done');
    } catch (error) {
      setStatus(error.message || 'Transcription/NLU failed');
      speak('I hit an error while processing that request. Please try again.');
    }
  };

  mediaRecorder.stop();
});

if (speechSupported) {
  if (typeof window.speechSynthesis.onvoiceschanged !== 'undefined') {
    window.speechSynthesis.onvoiceschanged = ensureVoiceSetup;
  }
}

ensureVoiceSetup();
createChat();

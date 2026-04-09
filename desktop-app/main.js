const path = require('node:path');
const fs = require('node:fs');
const os = require('node:os');
const { spawn } = require('node:child_process');
const { app, BrowserWindow, ipcMain, shell } = require('electron');
const dotenv = require('dotenv');
const OpenAI = require('openai');

dotenv.config({ path: path.join(__dirname, '.env') });

const STT_MODEL = process.env.OPENAI_STT_MODEL || 'whisper-1';
const NLU_MODEL = process.env.OPENAI_NLU_MODEL || 'gpt-4o-mini';
const ACTION_MODEL = process.env.OPENAI_ACTION_MODEL || 'gpt-4o-mini';

const COMMAND_TIMEOUT_MS = 25000;
const MAX_ACTIONS = 4;
const WAKE_WORD_PATTERN = /^\s*fryday\b[:,]?\s*/i;

const BLOCKED_SHELL_RULES = [
  {
    pattern: /rm\s+-rf\s+\/(\s|$)/i,
    reason: 'Blocked destructive root deletion command.'
  },
  {
    pattern: /\b(shutdown|reboot|halt|poweroff)\b/i,
    reason: 'Blocked system power command.'
  },
  {
    pattern: /\bmkfs(\.|\s)/i,
    reason: 'Blocked disk formatting command.'
  },
  {
    pattern: /\bdd\s+if=/i,
    reason: 'Blocked raw device write command.'
  },
  {
    pattern: />\s*\/dev\/(sd|disk|nvme)/i,
    reason: 'Blocked direct device output command.'
  },
  {
    pattern: /:\(\)\s*\{\s*:\|:\&\s*\};:/,
    reason: 'Blocked fork bomb command.'
  }
];

function createWindow() {
  const mainWindow = new BrowserWindow({
    width: 1280,
    height: 840,
    minWidth: 980,
    minHeight: 700,
    backgroundColor: '#09080f',
    title: 'EchoMind',
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false
    }
  });

  mainWindow.loadFile(path.join(__dirname, 'src', 'index.html'));
}

app.whenReady().then(() => {
  createWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

const MIME_EXT = {
  'audio/webm': 'webm',
  'audio/webm;codecs=opus': 'webm',
  'audio/ogg': 'ogg',
  'audio/ogg;codecs=opus': 'ogg',
  'audio/mp4': 'm4a',
  'audio/mpeg': 'mp3',
  'audio/wav': 'wav'
};

function truncateText(value, max = 1400) {
  if (typeof value !== 'string') {
    return '';
  }

  if (value.length <= max) {
    return value;
  }

  return `${value.slice(0, max)}...`;
}

function runProcess(command, args = [], options = {}) {
  return new Promise((resolve) => {
    const child = spawn(command, args, {
      cwd: options.cwd || os.homedir(),
      env: process.env,
      shell: options.shell === true,
      windowsHide: true
    });

    let stdout = '';
    let stderr = '';
    let timedOut = false;

    const timer = setTimeout(() => {
      timedOut = true;
      child.kill('SIGTERM');
    }, options.timeoutMs || COMMAND_TIMEOUT_MS);

    if (child.stdout) {
      child.stdout.on('data', (chunk) => {
        stdout = truncateText(`${stdout}${String(chunk)}`, 10000);
      });
    }

    if (child.stderr) {
      child.stderr.on('data', (chunk) => {
        stderr = truncateText(`${stderr}${String(chunk)}`, 10000);
      });
    }

    child.on('error', (error) => {
      clearTimeout(timer);
      resolve({
        success: false,
        code: -1,
        stdout,
        stderr: error.message,
        timedOut
      });
    });

    child.on('close', (code) => {
      clearTimeout(timer);
      resolve({
        success: code === 0 && !timedOut,
        code: typeof code === 'number' ? code : -1,
        stdout,
        stderr,
        timedOut
      });
    });
  });
}

function evaluateShellSafety(command) {
  for (const rule of BLOCKED_SHELL_RULES) {
    if (rule.pattern.test(command)) {
      return {
        blocked: true,
        reason: rule.reason
      };
    }
  }

  return {
    blocked: false,
    reason: ''
  };
}

function escapeAppleScriptText(text) {
  return text.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

function hasWakeWord(text) {
  return WAKE_WORD_PATTERN.test(text || '');
}

function stripWakeWord(text) {
  return String(text || '').replace(WAKE_WORD_PATTERN, '').trim();
}

function sanitizeHistory(history) {
  if (!Array.isArray(history)) {
    return [];
  }

  return history
    .filter((item) => item && (item.role === 'user' || item.role === 'assistant') && typeof item.content === 'string')
    .slice(-20)
    .map((item) => ({
      role: item.role,
      content: item.content
    }));
}

function parseJsonSafe(text) {
  if (typeof text !== 'string') {
    return null;
  }

  const cleaned = text
    .trim()
    .replace(/^```json\s*/i, '')
    .replace(/^```\s*/i, '')
    .replace(/\s*```$/, '');

  try {
    return JSON.parse(cleaned);
  } catch (_error) {
    return null;
  }
}

function sanitizeActions(actions) {
  if (!Array.isArray(actions)) {
    return [];
  }

  const clean = [];

  for (const action of actions) {
    if (!action || typeof action.type !== 'string') {
      continue;
    }

    const type = action.type.trim();

    if (type === 'shell_command' && typeof action.command === 'string' && action.command.trim()) {
      clean.push({
        type,
        command: action.command.trim().slice(0, 500),
        reason: typeof action.reason === 'string' ? action.reason.slice(0, 240) : ''
      });
      continue;
    }

    if (type === 'open_application' && typeof action.app === 'string' && action.app.trim()) {
      clean.push({
        type,
        app: action.app.trim().slice(0, 120),
        reason: typeof action.reason === 'string' ? action.reason.slice(0, 240) : ''
      });
      continue;
    }

    if (type === 'type_text' && typeof action.text === 'string' && action.text.trim()) {
      clean.push({
        type,
        text: action.text.slice(0, 600),
        reason: typeof action.reason === 'string' ? action.reason.slice(0, 240) : ''
      });
      continue;
    }

    if (type === 'open_url' && typeof action.url === 'string' && /^https?:\/\//i.test(action.url.trim())) {
      clean.push({
        type,
        url: action.url.trim().slice(0, 300),
        reason: typeof action.reason === 'string' ? action.reason.slice(0, 240) : ''
      });
    }
  }

  return clean.slice(0, MAX_ACTIONS);
}

function sanitizeChoiceOptions(options) {
  if (!Array.isArray(options)) {
    return [];
  }

  const cleaned = [];

  for (let index = 0; index < options.length; index += 1) {
    const option = options[index];
    if (!option || typeof option !== 'object') {
      continue;
    }

    const label = typeof option.label === 'string' && option.label.trim()
      ? option.label.trim().slice(0, 180)
      : `Option ${index + 1}`;

    const actions = sanitizeActions(option.actions);
    if (actions.length === 0) {
      continue;
    }

    cleaned.push({
      label,
      actions
    });
  }

  return cleaned.slice(0, 4);
}

async function executeOpenApplication(appName) {
  if (process.platform === 'darwin') {
    return runProcess('open', ['-a', appName]);
  }

  if (process.platform === 'win32') {
    const safeApp = appName.replace(/'/g, "''");
    return runProcess('powershell', ['-NoProfile', '-Command', `Start-Process -FilePath '${safeApp}'`]);
  }

  const primary = await runProcess('gtk-launch', [appName]);
  if (primary.success) {
    return primary;
  }

  return runProcess('xdg-open', [appName]);
}

async function executeTypeText(text) {
  if (process.platform === 'darwin') {
    const script = `tell application "System Events" to keystroke "${escapeAppleScriptText(text)}"`;
    return runProcess('osascript', ['-e', script]);
  }

  if (process.platform === 'win32') {
    const safeText = text.replace(/'/g, "''");
    const psCommand = `$wshell = New-Object -ComObject WScript.Shell; Start-Sleep -Milliseconds 120; $wshell.SendKeys('${safeText}')`;
    return runProcess('powershell', ['-NoProfile', '-Command', psCommand]);
  }

  return runProcess('xdotool', ['type', '--delay', '1', text]);
}

ipcMain.handle('transcribe-audio', async (_event, payload) => {
  const apiKey = process.env.OPENAI_API_KEY;

  if (!apiKey) {
    throw new Error('Missing OPENAI_API_KEY. Add it to desktop-app/.env before transcription.');
  }

  if (!payload || !payload.audioBase64) {
    throw new Error('Invalid audio payload.');
  }

  const mimeType = payload.mimeType || 'audio/webm';
  const extension = MIME_EXT[mimeType] || 'webm';
  const tempFile = path.join(os.tmpdir(), `echomind-${Date.now()}.${extension}`);

  try {
    const audioBuffer = Buffer.from(payload.audioBase64, 'base64');
    fs.writeFileSync(tempFile, audioBuffer);

    const client = new OpenAI({ apiKey });
    const transcription = await client.audio.transcriptions.create({
      file: fs.createReadStream(tempFile),
      model: STT_MODEL
    });

    return {
      text: (transcription && transcription.text) || ''
    };
  } catch (error) {
    throw new Error(`Transcription failed: ${error.message}`);
  } finally {
    if (fs.existsSync(tempFile)) {
      fs.unlinkSync(tempFile);
    }
  }
});

ipcMain.handle('analyze-conversation', async (_event, payload) => {
  const apiKey = process.env.OPENAI_API_KEY;

  if (!apiKey) {
    throw new Error('Missing OPENAI_API_KEY. Add it to desktop-app/.env before NLU.');
  }

  if (!payload || typeof payload.userText !== 'string' || !payload.userText.trim()) {
    throw new Error('Invalid conversation payload.');
  }

  const trimmedText = payload.userText.trim();
  const history = sanitizeHistory(payload.history);
  const client = new OpenAI({ apiKey });

  const systemPrompt =
    'You are an NLU and conversation assistant. Return STRICT JSON only with keys: intent (string), entities (array of {name,value}), contextSummary (string), assistantReply (string). Keep assistantReply concise and helpful.';

  const messages = [
    { role: 'system', content: systemPrompt },
    ...history.map((turn) => ({ role: turn.role, content: turn.content })),
    { role: 'user', content: trimmedText }
  ];

  try {
    const completion = await client.chat.completions.create({
      model: NLU_MODEL,
      messages,
      temperature: 0.2
    });

    const raw = completion.choices?.[0]?.message?.content || '';
    const parsed = parseJsonSafe(raw);

    if (parsed) {
      return {
        intent: typeof parsed.intent === 'string' ? parsed.intent : 'unknown',
        entities: Array.isArray(parsed.entities) ? parsed.entities : [],
        contextSummary: typeof parsed.contextSummary === 'string' ? parsed.contextSummary : '',
        assistantReply: typeof parsed.assistantReply === 'string' ? parsed.assistantReply : raw
      };
    }

    return {
      intent: 'unknown',
      entities: [],
      contextSummary: 'NLU output was not strict JSON.',
      assistantReply: raw || 'I heard you. Could you rephrase that?'
    };
  } catch (error) {
    throw new Error(`NLU failed: ${error.message}`);
  }
});

ipcMain.handle('plan-system-actions', async (_event, payload) => {
  const apiKey = process.env.OPENAI_API_KEY;

  if (!apiKey) {
    throw new Error('Missing OPENAI_API_KEY. Add it to desktop-app/.env before task planning.');
  }

  if (!payload || typeof payload.userText !== 'string') {
    throw new Error('Invalid task planning payload.');
  }

  const userText = payload.userText.trim();

  if (!hasWakeWord(userText)) {
    return {
      wakeWordDetected: false,
      assistantReply: 'Wake word not detected. Start your command with Fryday.',
      clarifyNeeded: false,
      options: [],
      actions: []
    };
  }

  const strippedCommand = stripWakeWord(userText);
  if (!strippedCommand) {
    return {
      wakeWordDetected: true,
      assistantReply: 'Ready. Say Fryday followed by what you want me to do.',
      clarifyNeeded: false,
      options: [],
      actions: []
    };
  }

  const history = sanitizeHistory(payload.history);
  const client = new OpenAI({ apiKey });

  const plannerPrompt =
    'You are Fryday, a local machine task planner. Convert user request into minimal executable actions. Return STRICT JSON only with keys: assistantReply (string), clarifyNeeded (boolean), options (array), actions (array). Each action must be one of: {type:"shell_command", command:"...", reason:"..."}, {type:"open_application", app:"...", reason:"..."}, {type:"type_text", text:"...", reason:"..."}, {type:"open_url", url:"https://...", reason:"..."}. If there are multiple valid paths, set clarifyNeeded=true and provide options as [{label:"...", actions:[...]}]. When clarifyNeeded=true, keep actions empty. If single clear path, set clarifyNeeded=false and return actions. Never include destructive commands (disk format, reboot, shutdown, rm -rf /). Prefer 0-3 actions.';

  const messages = [
    { role: 'system', content: plannerPrompt },
    ...history.map((turn) => ({ role: turn.role, content: turn.content })),
    { role: 'user', content: strippedCommand }
  ];

  try {
    const completion = await client.chat.completions.create({
      model: ACTION_MODEL,
      messages,
      temperature: 0.1
    });

    const raw = completion.choices?.[0]?.message?.content || '';
    const parsed = parseJsonSafe(raw);

    if (!parsed) {
      return {
        wakeWordDetected: true,
        assistantReply: raw || 'I understood the wake word but could not build a task plan.',
        clarifyNeeded: false,
        options: [],
        actions: []
      };
    }

    const clarifyNeeded = Boolean(parsed.clarifyNeeded);
    const options = sanitizeChoiceOptions(parsed.options);
    const actions = sanitizeActions(parsed.actions);

    return {
      wakeWordDetected: true,
      assistantReply: typeof parsed.assistantReply === 'string' ? parsed.assistantReply : 'Plan created.',
      clarifyNeeded: clarifyNeeded && options.length > 1,
      options: clarifyNeeded && options.length > 1 ? options : [],
      actions: clarifyNeeded ? [] : actions
    };
  } catch (error) {
    throw new Error(`Task planning failed: ${error.message}`);
  }
});

ipcMain.handle('execute-system-actions', async (_event, payload) => {
  if (!payload || !Array.isArray(payload.actions)) {
    throw new Error('Invalid action execution payload.');
  }

  const actions = sanitizeActions(payload.actions);
  const results = [];

  for (let index = 0; index < actions.length; index += 1) {
    const action = actions[index];

    if (action.type === 'shell_command') {
      const safety = evaluateShellSafety(action.command);
      if (safety.blocked) {
        results.push({
          index: index + 1,
          type: action.type,
          action: action.command,
          success: false,
          output: safety.reason
        });
        continue;
      }

      const execResult = await runProcess(action.command, [], { shell: true });
      const mergedOutput = `${execResult.stdout}\n${execResult.stderr}`.trim();

      results.push({
        index: index + 1,
        type: action.type,
        action: action.command,
        success: execResult.success,
        output: truncateText(
          execResult.timedOut ? `${mergedOutput}\nCommand timed out.` : mergedOutput,
          1800
        )
      });
      continue;
    }

    if (action.type === 'open_application') {
      const openResult = await executeOpenApplication(action.app);
      const mergedOutput = `${openResult.stdout}\n${openResult.stderr}`.trim();

      results.push({
        index: index + 1,
        type: action.type,
        action: action.app,
        success: openResult.success,
        output: truncateText(mergedOutput || 'Open application request sent.', 1800)
      });
      continue;
    }

    if (action.type === 'type_text') {
      const typeResult = await executeTypeText(action.text);
      const mergedOutput = `${typeResult.stdout}\n${typeResult.stderr}`.trim();

      results.push({
        index: index + 1,
        type: action.type,
        action: truncateText(action.text, 180),
        success: typeResult.success,
        output: truncateText(mergedOutput || 'Text typing request sent.', 1800)
      });
      continue;
    }

    if (action.type === 'open_url') {
      try {
        await shell.openExternal(action.url);
        results.push({
          index: index + 1,
          type: action.type,
          action: action.url,
          success: true,
          output: 'URL opened in default browser.'
        });
      } catch (error) {
        results.push({
          index: index + 1,
          type: action.type,
          action: action.url,
          success: false,
          output: error.message
        });
      }
    }
  }

  const successCount = results.filter((item) => item.success).length;

  return {
    results,
    successCount,
    failureCount: results.length - successCount
  };
});

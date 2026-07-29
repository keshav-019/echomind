const path = require('node:path');
const { app, BrowserWindow, Tray, Menu, globalShortcut, ipcMain, session } = require('electron');
const dotenv = require('dotenv');
const WebSocket = require('ws');

dotenv.config({ path: path.join(__dirname, '.env') });

const AGENT_WS_URL = process.env.AGENT_WS_URL || 'ws://127.0.0.1:8765/ws';
const AGENT_HTTP_URL = AGENT_WS_URL.replace(/^ws/, 'http').replace(/\/ws$/, '');
const TOGGLE_SHORTCUT = process.env.ECHOMIND_TOGGLE_SHORTCUT || 'CommandOrControl+Shift+E';
const RECONNECT_DELAY_MS = 3000;

const MIME_EXTENSIONS = {
  'audio/webm': 'webm',
  'audio/webm;codecs=opus': 'webm',
  'audio/ogg': 'ogg',
  'audio/wav': 'wav',
  'audio/mp4': 'm4a'
};

let mainWindow = null;
let tray = null;
let ws = null;
let reconnectTimer = null;

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1180,
    height: 780,
    minWidth: 860,
    minHeight: 600,
    backgroundColor: '#09080f',
    title: 'EchoMind',
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false
    }
  });

  mainWindow.loadFile(path.join(__dirname, 'src', 'index.html'));

  mainWindow.once('ready-to-show', () => {
    mainWindow.show();
  });

  mainWindow.on('close', (event) => {
    if (!app.isQuitting) {
      event.preventDefault();
      mainWindow.hide();
    }
  });
}

function toggleWindow() {
  if (!mainWindow) {
    return;
  }

  if (mainWindow.isVisible()) {
    mainWindow.hide();
  } else {
    mainWindow.show();
    mainWindow.focus();
  }
}

function createTray() {
  tray = new Tray(path.join(__dirname, 'src', 'assets', 'tray-icon.png'));
  tray.setToolTip('EchoMind');
  tray.setContextMenu(
    Menu.buildFromTemplate([
      { label: 'Show / Hide', click: toggleWindow },
      { type: 'separator' },
      {
        label: 'Quit',
        click: () => {
          app.isQuitting = true;
          app.quit();
        }
      }
    ])
  );
  tray.on('click', toggleWindow);
}

function sendToRenderer(channel, payload) {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send(channel, payload);
  }
}

function connectAgent() {
  clearTimeout(reconnectTimer);
  ws = new WebSocket(AGENT_WS_URL);

  ws.on('open', () => {
    sendToRenderer('agent:connection', { connected: true });
  });

  ws.on('message', (data) => {
    try {
      const event = JSON.parse(data.toString());
      sendToRenderer('agent:event', event);
    } catch (_error) {
      sendToRenderer('agent:event', {
        type: 'error',
        payload: { message: 'Received malformed message from agent service.' }
      });
    }
  });

  const scheduleReconnect = () => {
    sendToRenderer('agent:connection', { connected: false });
    reconnectTimer = setTimeout(connectAgent, RECONNECT_DELAY_MS);
  };

  ws.on('close', scheduleReconnect);
  ws.on('error', scheduleReconnect);
}

function sendToAgent(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
    return true;
  }
  return false;
}

ipcMain.handle('agent:send-message', (_event, text) => {
  const sent = sendToAgent({ type: 'user_message', text });
  if (!sent) {
    throw new Error('Not connected to the EchoMind agent service.');
  }
});

ipcMain.handle('agent:respond-approval', (_event, { callId, approved }) => {
  const sent = sendToAgent({ type: 'approval_response', call_id: callId, approved });
  if (!sent) {
    throw new Error('Not connected to the EchoMind agent service.');
  }
});

ipcMain.handle('voice:transcribe', async (_event, { audioBase64, mimeType }) => {
  const extension = MIME_EXTENSIONS[mimeType] || 'webm';
  const buffer = Buffer.from(audioBase64, 'base64');
  const formData = new FormData();
  formData.append('file', new Blob([buffer], { type: mimeType }), `speech.${extension}`);

  const response = await fetch(`${AGENT_HTTP_URL}/transcribe`, {
    method: 'POST',
    body: formData
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`Transcription failed: ${detail}`);
  }

  const body = await response.json();
  return { text: body.text };
});

ipcMain.handle('voice:speak', async (_event, text) => {
  const response = await fetch(`${AGENT_HTTP_URL}/speak`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text })
  });

  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`Speech synthesis failed: ${detail}`);
  }

  const arrayBuffer = await response.arrayBuffer();
  return { audioBase64: Buffer.from(arrayBuffer).toString('base64') };
});

app.whenReady().then(() => {
  session.defaultSession.setPermissionRequestHandler((_webContents, permission, callback) => {
    callback(permission === 'media');
  });

  createWindow();
  createTray();
  connectAgent();

  globalShortcut.register(TOGGLE_SHORTCUT, toggleWindow);

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    } else {
      toggleWindow();
    }
  });
});

app.on('will-quit', () => {
  globalShortcut.unregisterAll();
  clearTimeout(reconnectTimer);
  if (ws) {
    ws.removeAllListeners();
    ws.close();
  }
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});

const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('echoMind', {
  sendMessage: (text) => ipcRenderer.invoke('agent:send-message', text),
  respondApproval: (callId, approved) => ipcRenderer.invoke('agent:respond-approval', { callId, approved }),
  onEvent: (callback) => {
    const listener = (_event, payload) => callback(payload);
    ipcRenderer.on('agent:event', listener);
    return () => ipcRenderer.removeListener('agent:event', listener);
  },
  onConnectionStatus: (callback) => {
    const listener = (_event, payload) => callback(payload);
    ipcRenderer.on('agent:connection', listener);
    return () => ipcRenderer.removeListener('agent:connection', listener);
  },
  transcribeAudio: (audioBase64, mimeType) => ipcRenderer.invoke('voice:transcribe', { audioBase64, mimeType }),
  speakText: (text) => ipcRenderer.invoke('voice:speak', text)
});

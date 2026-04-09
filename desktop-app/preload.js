const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('echoMind', {
  transcribeAudio: (payload) => ipcRenderer.invoke('transcribe-audio', payload),
  analyzeConversation: (payload) => ipcRenderer.invoke('analyze-conversation', payload),
  planSystemActions: (payload) => ipcRenderer.invoke('plan-system-actions', payload),
  executeSystemActions: (payload) => ipcRenderer.invoke('execute-system-actions', payload)
});

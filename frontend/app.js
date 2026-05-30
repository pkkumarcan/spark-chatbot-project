// ==============================================================================
// Spark Chatbot Project - Unified Frontend Core Logic
// ==============================================================================

// 1. View & Configuration State Management
let currentView = 'chat';
let activeJobs = [];
let activeImageJobs = [];
let stagedImageBase64 = null;
let mediaRecorder = null;
let audioChunks = [];

// Track currently preloaded models on each physical GPU
let loadedModels = {
  a0: localStorage.getItem('spark_loaded_model_a0') || 'flux1-schnell-q8.gguf',
  a1: localStorage.getItem('spark_loaded_model_a1') || 'distil-large-v3',
  b0: localStorage.getItem('spark_loaded_model_b0') || '',
  b1: localStorage.getItem('spark_loaded_model_b1') || 'af_bella',
  c0: localStorage.getItem('spark_loaded_model_c0') || ''
};

// Default API mappings load from localStorage fallback
const config = {
  nodeAUrl: localStorage.getItem('spark_node_a_url') || 'http://localhost:8000',
  nodeBUrl: localStorage.getItem('spark_node_b_url') || 'http://localhost:8000',
  apiKey: localStorage.getItem('spark_api_key') || ''
};

let chatHistoryData = [];
try {
  chatHistoryData = JSON.parse(localStorage.getItem('spark_chat_history') || '[]');
} catch (e) {
  console.error('Failed to parse chat history:', e);
}

document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('nodeAUrl').value = config.nodeAUrl;
  document.getElementById('nodeBUrl').value = config.nodeBUrl;
  document.getElementById('apiKey').value = config.apiKey;
  
  // Load saved jobs from storage
  const savedJobs = JSON.parse(localStorage.getItem('spark_active_jobs') || '[]');
  activeJobs = savedJobs;
  renderJobTable();

  const savedImageJobs = JSON.parse(localStorage.getItem('spark_active_image_jobs') || '[]');
  activeImageJobs = savedImageJobs;
  renderImageJobTable();
  
  // Load and render saved chat bubbles
  const chatHistoryContainer = document.getElementById('chatHistory');
  if (chatHistoryContainer && chatHistoryData.length > 0) {
    chatHistoryContainer.innerHTML = '';
    chatHistoryData.forEach(msg => {
      appendChatBubble(msg.content, msg.role === 'user' ? 'user' : 'assistant', null, msg.imageUrl || null);
    });
  }
  
  // Start job polling loops (Runs every 5 seconds)
  setInterval(pollActiveJobs, 5000);
  setInterval(pollActiveImageJobs, 5000);
  
  // Restore dynamic GPU VRAM visual cards
  initGpuCardsUI();
  
  // Start system diagnostics status polling
  pollDiagnostics();
  setInterval(pollDiagnostics, 5000);
});

function switchView(viewName) {
  currentView = viewName;
  document.querySelectorAll('.panel-view').forEach(panel => {
    panel.classList.remove('active');
  });
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.classList.remove('active');
    btn.setAttribute('aria-selected', 'false');
  });
  
  const activePanel = document.getElementById(`view-${viewName}`);
  if (activePanel) activePanel.classList.add('active');
  
  // Match navigation tabs exactly using data-view attribute
  const targetBtn = document.querySelector(`.tab-btn[data-view="${viewName}"]`);
  if (targetBtn) {
    targetBtn.classList.add('active');
    targetBtn.setAttribute('aria-selected', 'true');
  }
}

function saveSettings() {
  let nodeA = document.getElementById('nodeAUrl').value.trim();
  let nodeB = document.getElementById('nodeBUrl').value.trim();
  const key = document.getElementById('apiKey').value.trim();
  
  // Strip trailing slashes programmatically to avoid double-slash REST URL errors
  if (nodeA.endsWith('/')) nodeA = nodeA.slice(0, -1);
  if (nodeB.endsWith('/')) nodeB = nodeB.slice(0, -1);
  
  config.nodeAUrl = nodeA;
  config.nodeBUrl = nodeB;
  config.apiKey = key;
  
  localStorage.setItem('spark_node_a_url', nodeA);
  localStorage.setItem('spark_node_b_url', nodeB);
  localStorage.setItem('spark_api_key', key);
  
  alert('Configuration successfully saved and synced!');
}

// ─── 2. STREAMING CHAT INTERACTION (NODE B / OLLAMA) ─────────────────

function escapeHtml(text) {
  if (!text) return '';
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

async function submitTextMessage() {
  const inputEl = document.getElementById('chatInput');
  const sendBtn = document.getElementById('sendChatBtn');
  const text = inputEl.value.trim();
  if (!text && !stagedImageBase64) return;
  
  const stagedImgForBubble = stagedImageBase64;
  inputEl.value = '';
  appendChatBubble(text, 'user', null, stagedImgForBubble);
  
  // Save user message to persistent local history
  const userMsg = { role: 'user', content: text };
  if (stagedImgForBubble) {
    userMsg.imageUrl = stagedImgForBubble;
  }
  chatHistoryData.push(userMsg);
  localStorage.setItem('spark_chat_history', JSON.stringify(chatHistoryData));
  
  // Create response placeholder
  const bubbleId = `bubble_${Date.now()}`;
  const responseBubble = appendChatBubble('', 'assistant', bubbleId);
  
  // Visual loading state
  if (inputEl) inputEl.disabled = true;
  if (sendBtn) {
    sendBtn.disabled = true;
    sendBtn.innerHTML = 'Sending...';
  }
  
  try {
    const msgObj = { role: 'user', content: text };
    if (stagedImgForBubble) {
      const base64Data = stagedImgForBubble.split(',')[1];
      msgObj.images = [base64Data];
    }

    const chatGpuSelect = document.getElementById('chatGpuSelect');
    const targetGpu = chatGpuSelect ? chatGpuSelect.value : 'b0';
    const selectedModel = loadedModels[targetGpu] || (document.getElementById(`gpu-select-${targetGpu}`) ? document.getElementById(`gpu-select-${targetGpu}`).value : 'qwen3:4b');

    // Build full context history array mapped for server schemas
    const mappedHistory = chatHistoryData.map(m => {
      const payloadMsg = { role: m.role, content: m.content };
      if (m.imageUrl) {
        payloadMsg.images = [m.imageUrl.split(',')[1]];
      }
      return payloadMsg;
    });

    const chatPayload = {
      messages: mappedHistory,
      system_prompt: "You are Spark, a powerful private AI command center.",
      model: selectedModel,
      gpu: targetGpu
    };

    clearStagedImage();

    // Call Node B Streaming Chat Endpoint
    const response = await fetch(`${config.nodeBUrl}/node_b/chat/text`, {
      method: 'POST',
      headers: { 
        'Content-Type': 'application/json',
        'X-API-Key': config.apiKey
      },
      body: JSON.stringify(chatPayload)
    });
    
    if (!response.ok) {
      throw new Error(`Server returned code ${response.status}`);
    }
    
    // Parse SSE Stream chunk-by-chunk
    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let chunkBuffer = '';
    let completeText = '';
    
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      
      chunkBuffer += decoder.decode(value, { stream: true });
      const lines = chunkBuffer.split('\n');
      
      // Keep last incomplete line in buffer
      chunkBuffer = lines.pop();
      
      for (let line of lines) {
        line = line.trim();
        if (line.startsWith('data:')) {
          const rawData = line.replace('data:', '').trim();
          try {
            if (rawData.startsWith('[ERROR]')) {
              completeText += `\n[System Failover Error]: ${rawData}`;
              responseBubble.textContent = completeText;
            } else {
              const parsed = JSON.parse(rawData);
              const word = parsed.message?.content || '';
              completeText += word;
              responseBubble.textContent = completeText;
              
              // Keep chat view scrolled to bottom
              const chatHistory = document.getElementById('chatHistory');
              chatHistory.scrollTop = chatHistory.scrollHeight;
            }
          } catch (e) {
            // Silence JSON parsing errors on partial chunks
          }
        }
      }
    }
    
    // Save final completed assistant response to history
    const assistantMsg = { role: 'assistant', content: completeText };
    chatHistoryData.push(assistantMsg);
    localStorage.setItem('spark_chat_history', JSON.stringify(chatHistoryData));
    
  } catch (err) {
    console.error('Chat execution failed:', err);
    responseBubble.textContent = `[Connection Error]: Failed to reach Node B middleware: ${err.message}`;
  } finally {
    if (inputEl) {
      inputEl.disabled = false;
      inputEl.focus();
    }
    if (sendBtn) {
      sendBtn.disabled = false;
      sendBtn.textContent = 'Send';
    }
  }
}

function handleChatSubmit(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    submitTextMessage();
  }
}

function appendChatBubble(text, sender, id = null, imageUrl = null) {
  const container = document.getElementById('chatHistory');
  const bubble = document.createElement('div');
  bubble.className = `chat-bubble ${sender}`;
  
  if (imageUrl) {
    const img = document.createElement('img');
    img.src = imageUrl;
    img.style.maxWidth = '100%';
    img.style.borderRadius = '8px';
    img.style.marginBottom = '0.5rem';
    img.style.display = 'block';
    bubble.appendChild(img);
  }
  
  const textSpan = document.createElement('span');
  textSpan.textContent = text;
  bubble.appendChild(textSpan);
  
  if (id) bubble.id = id;
  
  container.appendChild(bubble);
  container.scrollTop = container.scrollHeight;
  return bubble;
}

function triggerImageAttachment() {
  document.getElementById('chatImageFileInput').click();
}

function handleImageAttachment(event) {
  const file = event.target.files[0];
  if (!file) return;
  
  const reader = new FileReader();
  reader.onload = function(e) {
    stagedImageBase64 = e.target.result;
    document.getElementById('chatStagedImagePreview').src = stagedImageBase64;
    document.getElementById('chatStagedImageZone').style.display = 'flex';
  };
  reader.readAsDataURL(file);
}

function clearStagedImage() {
  stagedImageBase64 = null;
  document.getElementById('chatImageFileInput').value = '';
  document.getElementById('chatStagedImageZone').style.display = 'none';
  document.getElementById('chatStagedImagePreview').src = '';
}

// ─── 3. VOICE RECORDING, STT & TTS FLOWS (NODE B) ────────────────────

async function toggleVoiceRecording() {
  const micBtn = document.getElementById('micBtn');
  const statusEl = document.getElementById('voiceStatus');
  
  if (mediaRecorder && mediaRecorder.state === 'recording') {
    // Stop recording
    mediaRecorder.stop();
    micBtn.classList.remove('recording');
    statusEl.textContent = 'Processing audio current...';
    return;
  }
  
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream);
    audioChunks = [];
    
    mediaRecorder.ondataavailable = (event) => {
      audioChunks.push(event.data);
    };
    
    mediaRecorder.onstop = async () => {
      const audioBlob = new Blob(audioChunks, { type: 'audio/wav' });
      await processVoiceInput(audioBlob);
    };
    
    mediaRecorder.start();
    micBtn.classList.add('recording');
    statusEl.textContent = 'Recording transmission... Tap again to finish.';
  } catch (err) {
    console.error('Mic access denied:', err);
    statusEl.textContent = 'Error: Microphone access denied or unavailable.';
  }
}

async function processVoiceInput(blob) {
  const statusEl = document.getElementById('voiceStatus');
  try {
    const formData = new FormData();
    formData.append('file', blob, 'voice_input.wav');
    
    const voiceGpuSelect = document.getElementById('voiceGpuSelect');
    const targetGpu = voiceGpuSelect ? voiceGpuSelect.value : 'a1';
    
    let device = 'cuda';
    let whisperModel = loadedModels[targetGpu] || 'distil-large-v3';
    let node = 'NodeA';
    let gpuIndex = '1';
    
    if (targetGpu.startsWith('a')) {
      node = 'NodeA';
      gpuIndex = targetGpu.slice(1);
    } else if (targetGpu.startsWith('b')) {
      node = 'NodeB';
      gpuIndex = targetGpu.slice(1);
    } else if (targetGpu.startsWith('c')) {
      node = 'NodeB';
      gpuIndex = '2'; // Control PC GPU mapped to index 2 locally
    }
    
    formData.append('device', device);
    formData.append('whisper_model', whisperModel);
    formData.append('node', node);
    formData.append('gpu_index', gpuIndex);
    
    // 1. Transcribe voice on Node B (distil-whisper)
    const transcribeRes = await fetch(`${config.nodeBUrl}/node_b/voice/transcribe`, {
      method: 'POST',
      headers: {
        'X-API-Key': config.apiKey
      },
      body: formData
    });
    
    if (!transcribeRes.ok) throw new Error('Transcription service failed.');
    
    const transcribeData = await transcribeRes.json();
    const text = transcribeData.transcription;
    
    statusEl.textContent = `Transcribed (${transcribeData.device_used.toUpperCase()}): "${text}"`;
    
    // 2. Play voice synthesized response using Kokoro TTS on CPU
    const speakRes = await fetch(`${config.nodeBUrl}/node_b/voice/speak`, {
      method: 'POST',
      headers: { 
        'Content-Type': 'application/json',
        'X-API-Key': config.apiKey
      },
      body: JSON.stringify({ text: `Commander, I registered your command: ${text}` })
    });
    
    if (speakRes.ok) {
      const audioBlob = await speakRes.blob();
      const audioUrl = URL.createObjectURL(audioBlob);
      const player = document.getElementById('voicePlayer');
      player.src = audioUrl;
      player.play();
    }
  } catch (err) {
    console.error('Voice pipeline execution failed:', err);
    statusEl.textContent = `Pipeline error: ${err.message}`;
  }
}

// ─── 4. ASYNC VIDEO POLL SCHEDULER (NODE A) ──────────────────────────

async function submitVideoJob() {
  const promptEl = document.getElementById('videoPrompt');
  const btn = document.getElementById('submitVideoBtn');
  const prompt = promptEl.value.trim();
  if (!prompt) return;
  
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Queuing...';
  }
  promptEl.value = '';
  
  try {
    const videoGpuSelect = document.getElementById('videoGpuSelect');
    const targetGpu = videoGpuSelect ? videoGpuSelect.value : 'a0';

    // Post to Node B Proxy Video Generation Endpoint
    const res = await fetch(`${config.nodeBUrl}/node_b/gen/video/t2v`, {
      method: 'POST',
      headers: { 
        'Content-Type': 'application/json',
        'X-API-Key': config.apiKey
      },
      body: JSON.stringify({ prompt, gpu: targetGpu })
    });
    
    if (!res.ok) throw new Error(`Video gen endpoint returned status: ${res.status}`);
    
    const data = await res.json();
    const newJob = {
      job_id: data.job_id,
      prompt: prompt,
      model: 'wan_2.2_14b_q4',
      status: 'running',
      target_gpu: targetGpu,
      output_url: null
    };
    
    activeJobs.push(newJob);
    saveJobs();
    renderJobTable();
  } catch (err) {
    console.error('Failed to submit video generation job:', err);
    alert(`Video Job Submission Failed: ${err.message}`);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Generate Video';
    }
  }
}

async function pollActiveJobs() {
  const runningJobs = activeJobs.filter(j => j.status === 'running');
  if (runningJobs.length === 0) return;
  
  let stateUpdated = false;
  
  for (let job of runningJobs) {
    try {
      const res = await fetch(`${config.nodeBUrl}/job/${job.job_id}/status`, {
        headers: {
          'X-API-Key': config.apiKey
        }
      });
      if (res.ok) {
        const data = await res.json();
        
        if (data.status !== 'running') {
          job.status = data.status;
          job.output_url = data.output_url ? `${config.nodeBUrl}${data.output_url}` : null;
          job.target_gpu = data.target_gpu || job.target_gpu;
          stateUpdated = true;
          console.log(`Job ${job.job_id} resolved to status: ${data.status}`);
        }
      }
    } catch (err) {
      console.warn(`Failed to poll status for job ${job.job_id}:`, err);
    }
  }
  
  if (stateUpdated) {
    saveJobs();
    renderJobTable();
  }
}

function getGpuBadgeHtml(gpuKey) {
  if (!gpuKey) return `<span style="color: var(--text-muted); font-style: italic;">-</span>`;
  
  let label = '';
  let border = '';
  let bg = '';
  
  if (gpuKey === 'a0') {
    label = 'Node A - GPU 0';
    border = '1px solid rgba(37, 99, 168, 0.4)';
    bg = 'var(--blue-glow)';
  } else if (gpuKey === 'a1') {
    label = 'Node A - GPU 1';
    border = '1px solid rgba(15, 110, 86, 0.4)';
    bg = 'var(--teal-glow)';
  } else if (gpuKey === 'b0') {
    label = 'Node B - GPU 0';
    border = '1px solid rgba(196, 169, 106, 0.4)';
    bg = 'var(--amber-glow)';
  } else if (gpuKey === 'b1') {
    label = 'Node B - GPU 1';
    border = '1px solid rgba(196, 106, 106, 0.4)';
    bg = 'rgba(196, 106, 106, 0.15)';
  } else if (gpuKey === 'c0') {
    label = 'Control PC';
    border = '1px solid rgba(162, 108, 196, 0.4)';
    bg = 'rgba(162, 108, 196, 0.15)';
  } else {
    label = gpuKey;
    border = '1px solid var(--border-color)';
    bg = 'rgba(255,255,255,0.05)';
  }
  
  return `<span style="padding: 2px 6px; border-radius: 4px; font-size: 0.8rem; font-weight: 500; display: inline-block; border: ${border}; background: ${bg};">${label}</span>`;
}

function renderJobTable() {
  const tbody = document.getElementById('jobTableBody');
  tbody.innerHTML = '';
  
  if (activeJobs.length === 0) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align: center; color: var(--text-muted); font-style: italic;">No active generation jobs found.</td></tr>`;
    return;
  }
  
  // Render jobs in reverse chronological order
  [...activeJobs].reverse().forEach(job => {
    const tr = document.createElement('tr');
    
    let outputContent = `<span style="color: var(--text-muted); font-style: italic;">Pending...</span>`;
    if (job.status === 'completed' && job.output_url) {
      outputContent = `
        <div style="display:flex; flex-direction:column; gap:0.5rem;">
          <video src="${job.output_url}" controls autoplay loop muted playsinline style="max-width:240px; border-radius:8px; border:1px solid var(--border-color); box-shadow: 0 4px 15px rgba(0,0,0,0.3);"></video>
          <a href="${job.output_url}" target="_blank" style="color: var(--amber); font-weight: 600; text-decoration: none; font-size:0.85rem;">Download Render &rarr;</a>
        </div>
      `;
    } else if (job.status === 'failed') {
      outputContent = `<span style="color: #ff5f5f;">Failed</span>`;
    }
    
    const escapedPrompt = escapeHtml(job.prompt || '');
    const truncatedPrompt = escapedPrompt.length > 30 ? escapedPrompt.slice(0, 27) + '...' : escapedPrompt;
      
    tr.innerHTML = `
      <td style="font-family: monospace;">${job.job_id}</td>
      <td title="${escapedPrompt}">${escapedPrompt ? truncatedPrompt : '-'}</td>
      <td>${job.model}</td>
      <td>${getGpuBadgeHtml(job.target_gpu)}</td>
      <td><span class="job-status-badge ${job.status}">${job.status}</span></td>
      <td>${outputContent}</td>
    `;
    tbody.appendChild(tr);
  });
}

function saveJobs() {
  localStorage.setItem('spark_active_jobs', JSON.stringify(activeJobs));
}

// ─── 5. ASYNC IMAGE STUDIO SCHEDULER (NODE A) ─────────────────────────

async function submitImageJob() {
  const promptEl = document.getElementById('imagePrompt');
  const btn = document.getElementById('submitImageBtn');
  const prompt = promptEl.value.trim();
  if (!prompt) return;
  
  const aspectEl = document.getElementById('imageAspectRatio');
  const aspect = aspectEl.value;
  const [width, height] = aspect.split('x').map(Number);
  
  const imageGpuSelect = document.getElementById('imageGpuSelect');
  const targetGpu = imageGpuSelect ? imageGpuSelect.value : 'a0';

  // Read preloaded model on the target GPU
  const model = loadedModels[targetGpu] || (document.getElementById(`gpu-select-${targetGpu}`) ? document.getElementById(`gpu-select-${targetGpu}`).value : 'flux1-schnell-q8.gguf');
  
  // Dynamically allocate optimal sampling steps: Schnell needs 4 fast steps, Dev needs 30 heavy steps
  const steps = model.includes('dev') ? 30 : 4;
  
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Queuing...';
  }
  promptEl.value = '';
  
  try {
    const res = await fetch(`${config.nodeBUrl}/node_b/gen/image/t2i`, {
      method: 'POST',
      headers: { 
        'Content-Type': 'application/json',
        'X-API-Key': config.apiKey
      },
      body: JSON.stringify({ prompt, width, height, steps, model, gpu: targetGpu })
    });
    
    if (!res.ok) throw new Error(`Image gen endpoint returned status: ${res.status}`);
    
    const data = await res.json();
    const newJob = {
      job_id: data.job_id,
      prompt: prompt,
      model: model.includes('flux2') ? 'Flux 2 Dev' : (model.includes('wan') ? 'Wan 2.2 Video' : 'Flux 1 Schnell'),
      status: 'running',
      target_gpu: targetGpu,
      output_url: null
    };
    
    activeImageJobs.push(newJob);
    saveImageJobs();
    renderImageJobTable();
  } catch (err) {
    console.error('Failed to submit image generation job:', err);
    alert(`Image Job Submission Failed: ${err.message}`);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Generate Image';
    }
  }
}

async function pollActiveImageJobs() {
  const runningJobs = activeImageJobs.filter(j => j.status === 'running');
  if (runningJobs.length === 0) return;
  
  let stateUpdated = false;
  
  for (let job of runningJobs) {
    try {
      const res = await fetch(`${config.nodeBUrl}/job/${job.job_id}/status`, {
        headers: {
          'X-API-Key': config.apiKey
        }
      });
      if (res.ok) {
        const data = await res.json();
        
        if (data.status !== 'running') {
          job.status = data.status;
          job.output_url = data.output_url ? `${config.nodeBUrl}${data.output_url}` : null;
          job.target_gpu = data.target_gpu || job.target_gpu;
          stateUpdated = true;
        }
      }
    } catch (err) {
      console.warn(`Failed to poll status for image job ${job.job_id}:`, err);
    }
  }
  
  if (stateUpdated) {
    saveImageJobs();
    renderImageJobTable();
  }
}

function renderImageJobTable() {
  const tbody = document.getElementById('imageJobTableBody');
  tbody.innerHTML = '';
  
  if (activeImageJobs.length === 0) {
    tbody.innerHTML = `<tr><td colspan="6" style="text-align: center; color: var(--text-muted); font-style: italic;">No active image jobs found.</td></tr>`;
    return;
  }
  
  [...activeImageJobs].reverse().forEach(job => {
    const tr = document.createElement('tr');
    
    let outputContent = `<span style="color: var(--text-muted); font-style: italic;">Pending...</span>`;
    if (job.status === 'completed' && job.output_url) {
      outputContent = `
        <div style="display:flex; flex-direction:column; gap:0.5rem;">
          <img src="${job.output_url}" style="max-width:120px; max-height:120px; border-radius:6px; border:1px solid var(--border-color); object-fit:cover;">
          <a href="${job.output_url}" target="_blank" style="color: var(--blue); font-weight: 600; text-decoration: none; font-size:0.85rem;">View Full Resolution &rarr;</a>
        </div>
      `;
    } else if (job.status === 'failed') {
      outputContent = `<span style="color: #ff5f5f;">Failed</span>`;
    }
    
    const escapedPrompt = escapeHtml(job.prompt || '');
    const truncatedPrompt = escapedPrompt.length > 30 ? escapedPrompt.slice(0, 27) + '...' : escapedPrompt;
      
    tr.innerHTML = `
      <td style="font-family: monospace;">${job.job_id}</td>
      <td title="${escapedPrompt}">${escapedPrompt ? truncatedPrompt : '-'}</td>
      <td>${job.model}</td>
      <td>${getGpuBadgeHtml(job.target_gpu)}</td>
      <td><span class="job-status-badge ${job.status}">${job.status}</span></td>
      <td>${outputContent}</td>
    `;
    tbody.appendChild(tr);
  });
}

function saveImageJobs() {
  localStorage.setItem('spark_active_image_jobs', JSON.stringify(activeImageJobs));
}

async function pollDiagnostics() {
  const nodeBLight = document.getElementById('node-b-light');
  const nodeBStatus = document.getElementById('node-b-status');
  const nodeALight = document.getElementById('node-a-light');
  const nodeAStatus = document.getElementById('node-a-status');
  
  if (!nodeBLight || !nodeBStatus || !nodeALight || !nodeAStatus) return;
  
  try {
    const res = await fetch(`${config.nodeBUrl}/node_b/diagnostics`, {
      headers: {
        'X-API-Key': config.apiKey
      }
    });
    if (res.ok) {
      const data = await res.json();
      
      // Update Node B Status and Ollama Models
      if (data.node_b?.status === 'online') {
        if (data.node_b?.ollama === 'online') {
          nodeBLight.style.background = '#0f6e56'; // active green
          nodeBLight.style.boxShadow = '0 0 8px rgba(15, 110, 86, 0.8)';
          nodeBStatus.textContent = 'ONLINE (Ollama active)';
          nodeBStatus.style.color = '#eceae4';
          
          // Dynamically sync local models
          updateModelDropdown(data.node_b?.ollama_models);
        } else {
          nodeBLight.style.background = '#c4a96a'; // standby amber
          nodeBLight.style.boxShadow = '0 0 8px rgba(196, 169, 106, 0.8)';
          nodeBStatus.textContent = 'ONLINE (Ollama offline)';
          nodeBStatus.style.color = 'var(--amber)';
          updateModelDropdown(null);
        }
      } else {
        nodeBLight.style.background = '#a32d2d'; // offline red
        nodeBLight.style.boxShadow = '0 0 8px rgba(163, 45, 45, 0.8)';
        nodeBStatus.textContent = 'OFFLINE';
        nodeBStatus.style.color = '#ff5f5f';
        updateModelDropdown(null);
      }
      
      // Update Node A Status
      if (data.node_a?.status === 'online') {
        if (data.node_a?.comfyui === 'online') {
          nodeALight.style.background = '#0f6e56'; // active green
          nodeALight.style.boxShadow = '0 0 8px rgba(15, 110, 86, 0.8)';
          nodeAStatus.textContent = 'ONLINE (ComfyUI active)';
          nodeAStatus.style.color = '#eceae4';
        } else {
          nodeALight.style.background = '#c4a96a'; // standby amber
          nodeALight.style.boxShadow = '0 0 8px rgba(196, 169, 106, 0.8)';
          nodeAStatus.textContent = 'ONLINE (ComfyUI offline)';
          nodeAStatus.style.color = 'var(--amber)';
        }
      } else {
        nodeALight.style.background = '#a32d2d'; // offline red
        nodeALight.style.boxShadow = '0 0 8px rgba(163, 45, 45, 0.8)';
        nodeAStatus.textContent = 'OFFLINE';
        nodeAStatus.style.color = '#ff5f5f';
      }
      
      // Update dynamic Orchestrator Action Button
      const actionBtn = document.getElementById('clusterActionBtn');
      const actionText = document.getElementById('clusterActionText');
      const actionIcon = document.getElementById('clusterActionIcon');
      
      if (actionBtn && actionText && actionIcon) {
        if (data.node_a?.status !== 'online') {
          // Node A is offline -> Boot remote Node A via SSH
          actionBtn.style.display = 'inline-flex';
          actionBtn.style.background = '#a32d2d'; // red alert
          actionBtn.style.borderColor = 'var(--red)';
          actionBtn.style.boxShadow = '0 0 10px rgba(163, 45, 45, 0.4)';
          actionText.textContent = 'Boot Node A (SSH)';
          actionBtn.dataset.actionType = 'boot_node_a';
          actionBtn.disabled = false;
        } else if (data.node_b?.ollama !== 'online') {
          // Node B Ollama is offline -> Boot Ollama locally
          actionBtn.style.display = 'inline-flex';
          actionBtn.style.background = 'var(--amber)'; // amber warning
          actionBtn.style.borderColor = 'var(--amber)';
          actionBtn.style.boxShadow = '0 0 10px rgba(196, 169, 106, 0.4)';
          actionText.textContent = 'Start Local Ollama';
          actionBtn.dataset.actionType = 'start_ollama';
          actionBtn.disabled = false;
        } else {
          // Everything is online -> Preload selected LLM model to GPU
          actionBtn.style.display = 'inline-flex';
          actionBtn.style.background = 'var(--teal)'; // clean teal active
          actionBtn.style.borderColor = 'var(--teal)';
          actionBtn.style.boxShadow = '0 0 10px rgba(15, 110, 86, 0.4)';
          actionText.textContent = 'Preload LLM VRAM';
          actionBtn.dataset.actionType = 'preload_model';
          actionBtn.disabled = false;
        }
      }
    } else {
      throw new Error('Connection failed');
    }
  } catch (err) {
    nodeBLight.style.background = '#a32d2d';
    nodeBLight.style.boxShadow = '0 0 8px rgba(163, 45, 45, 0.8)';
    nodeBStatus.textContent = 'OFFLINE';
    nodeBStatus.style.color = '#ff5f5f';
    updateModelDropdown(null);
    
    nodeALight.style.background = '#a32d2d';
    nodeALight.style.boxShadow = '0 0 8px rgba(163, 45, 45, 0.8)';
    nodeAStatus.textContent = 'OFFLINE';
    nodeAStatus.style.color = '#ff5f5f';
    
    // Show premium "Auto-Connect Localhost" recovery button on connection failure
    const actionBtn = document.getElementById('clusterActionBtn');
    const actionText = document.getElementById('clusterActionText');
    if (actionBtn && actionText) {
      actionBtn.style.display = 'inline-flex';
      actionBtn.style.background = 'var(--blue)';
      actionBtn.style.borderColor = 'var(--blue)';
      actionBtn.style.boxShadow = '0 0 10px rgba(37, 99, 168, 0.4)';
      actionText.textContent = 'Auto-Connect Localhost';
      actionBtn.dataset.actionType = 'autoconnect';
      actionBtn.disabled = false;
    }
  }
}

// Keep track of previously loaded models to avoid rebuilding unnecessarily
let lastOllamaModelsString = "";

function updateModelDropdown(localModels) {
  const gpuKeys = ['a0', 'a1', 'b0', 'b1', 'c0'];
  const modelsJson = JSON.stringify(localModels);
  if (modelsJson === lastOllamaModelsString) return;
  lastOllamaModelsString = modelsJson;
  
  gpuKeys.forEach(gpuKey => {
    const select = document.getElementById(`gpu-select-${gpuKey}`);
    if (!select) return;
    
    const currentValue = select.value;
    select.innerHTML = "";
    
    // 1. Text LLMs (Ollama)
    const optGroupText = document.createElement('optgroup');
    optGroupText.label = "Text LLMs (Ollama)";
    if (localModels && localModels.length > 0) {
      localModels.forEach(m => {
        const opt = document.createElement('option');
        opt.value = m;
        opt.textContent = `${m} (Ollama)`;
        optGroupText.appendChild(opt);
      });
    } else {
      const defaults = ["qwen3:4b", "qwen2.5-coder:32b", "deepseek-r1:8b"];
      defaults.forEach(m => {
        const opt = document.createElement('option');
        opt.value = m;
        opt.textContent = `${m} (Ollama Fallback)`;
        optGroupText.appendChild(opt);
      });
    }
    select.appendChild(optGroupText);
    
    // 2. Visual Engines
    const optGroupVisual = document.createElement('optgroup');
    optGroupVisual.label = "Visual Engines";
    const visualModels = [
      { value: "flux1-schnell-q8.gguf", name: "Flux 1 Schnell" },
      { value: "flux2-dev-Q8_0.gguf", name: "Flux 2 Dev (Heavy)" },
      { value: "wan2.2_14b_q4.gguf", name: "Wan 2.2 Video (14B)" }
    ];
    visualModels.forEach(m => {
      const opt = document.createElement('option');
      opt.value = m.value;
      opt.textContent = m.name;
      optGroupVisual.appendChild(opt);
    });
    select.appendChild(optGroupVisual);
    
    // 3. STT Whisper Models
    const optGroupStt = document.createElement('optgroup');
    optGroupStt.label = "STT Whisper Models";
    const sttModels = [
      { value: "distil-large-v3", name: "Whisper Distil V3" },
      { value: "base", name: "Whisper Base" },
      { value: "tiny", name: "Whisper Tiny" }
    ];
    sttModels.forEach(m => {
      const opt = document.createElement('option');
      opt.value = m.value;
      opt.textContent = m.name;
      optGroupStt.appendChild(opt);
    });
    select.appendChild(optGroupStt);
    
    // 4. TTS Kokoro Voices
    const optGroupTts = document.createElement('optgroup');
    optGroupTts.label = "TTS Kokoro Voices";
    const ttsModels = [
      { value: "af_bella", name: "Kokoro af_bella" },
      { value: "am_adam", name: "Kokoro am_adam" },
      { value: "bf_emma", name: "Kokoro bf_emma" }
    ];
    ttsModels.forEach(m => {
      const opt = document.createElement('option');
      opt.value = m.value;
      opt.textContent = m.name;
      optGroupTts.appendChild(opt);
    });
    select.appendChild(optGroupTts);
    
    // Restore current value if still exists in new options, otherwise default to card's preset
    const optionsArray = Array.from(select.options);
    if (currentValue && optionsArray.some(o => o.value === currentValue)) {
      select.value = currentValue;
    } else {
      if (gpuKey === 'a0') select.value = 'flux1-schnell-q8.gguf';
      else if (gpuKey === 'a1') select.value = 'distil-large-v3';
      else if (gpuKey === 'b0') select.value = (localModels && localModels.length > 0) ? localModels[0] : 'qwen3:4b';
      else if (gpuKey === 'b1') select.value = 'af_bella';
      else if (gpuKey === 'c0') select.value = (localModels && localModels.length > 0) ? localModels[0] : 'qwen3:4b';
    }
  });
}

// ─── 6. DYNAMIC GPU-CENTRIC ORCHESTRATOR INFRASTRUCTURE ───────────────

function initGpuCardsUI() {
  // Restore loaded models from localStorage, or set default states
  for (let gpuKey of ['a0', 'a1', 'b0', 'b1', 'c0']) {
    const savedModel = localStorage.getItem(`spark_loaded_model_${gpuKey}`);
    if (savedModel) {
      loadedModels[gpuKey] = savedModel;
    }
    
    // Set drop-down value
    const select = document.getElementById(`gpu-select-${gpuKey}`);
    if (select) {
      if (gpuKey !== 'b0') {
        select.value = loadedModels[gpuKey];
      }
    }
    
    // Update the visual status card
    updateGpuCardVisualState(gpuKey);
  }
}

function updateSelectedModel(gpuKey) {
  // Option change handler (no-op or reset)
}

function updateGpuCardVisualState(gpuKey) {
  const status = document.getElementById(`gpu-status-${gpuKey}`);
  const light = document.getElementById(`gpu-light-${gpuKey}`);
  const card = document.getElementById(`gpu-card-${gpuKey}`);
  if (!status || !light || !card) return;
  
  const modelName = loadedModels[gpuKey];
  if (modelName) {
    status.textContent = `Loaded: ${modelName}`;
    status.style.color = '#0f6e56'; // green
    light.style.background = '#0f6e56';
    light.style.boxShadow = '0 0 10px rgba(15, 110, 86, 0.9)';
    card.style.borderColor = 'rgba(15, 110, 86, 0.4)';
    card.style.boxShadow = '0 0 15px rgba(15, 110, 86, 0.15)';
  } else {
    status.textContent = 'Standby (Empty)';
    status.style.color = 'var(--text-muted)';
    light.style.background = '#c4a96a'; // standby amber
    light.style.boxShadow = '0 0 10px rgba(196, 169, 106, 0.6)';
    card.style.borderColor = 'var(--border-color)';
    card.style.boxShadow = 'none';
  }
}

async function loadGpuModel(gpuKey) {
  const select = document.getElementById(`gpu-select-${gpuKey}`);
  const btn = document.getElementById(`gpu-btn-${gpuKey}`);
  const status = document.getElementById(`gpu-status-${gpuKey}`);
  const card = document.getElementById(`gpu-card-${gpuKey}`);
  const light = document.getElementById(`gpu-light-${gpuKey}`);
  if (!select || !btn || !status || !card || !light) return;

  const modelName = select.value;
  btn.disabled = true;
  const oldText = btn.textContent;
  btn.textContent = 'Loading...';
  status.textContent = 'Initializing VRAM...';
  status.style.color = 'var(--amber)';

  // Pulse yellow light during loading
  light.style.background = '#c4a96a';
  light.style.boxShadow = '0 0 10px rgba(196, 169, 106, 0.9)';
  card.style.borderColor = 'rgba(196, 169, 106, 0.4)';

  try {
    const res = await fetch(`${config.nodeBUrl}/node_b/services/load_gpu_model`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-API-Key': config.apiKey
      },
      body: JSON.stringify({ gpu: gpuKey, model: modelName })
    });

    if (!res.ok) {
      throw new Error(`Load failed with code ${res.status}`);
    }

    loadedModels[gpuKey] = modelName;
    localStorage.setItem(`spark_loaded_model_${gpuKey}`, modelName);
    
    // Update visuals
    updateGpuCardVisualState(gpuKey);

    btn.textContent = 'Success!';
    btn.style.background = 'var(--teal)';
    btn.style.borderColor = 'var(--teal)';
    
    setTimeout(() => {
      btn.disabled = false;
      btn.textContent = 'Load';
      btn.style.background = '';
      btn.style.borderColor = '';
    }, 2000);

  } catch (err) {
    console.error(`Failed to load model on GPU ${gpuKey}:`, err);
    status.textContent = `Load Failed: ${err.message}`;
    status.style.color = '#ff5f5f';
    light.style.background = '#a32d2d';
    light.style.boxShadow = '0 0 10px rgba(163, 45, 45, 0.9)';
    card.style.borderColor = 'rgba(163, 45, 45, 0.4)';
    
    btn.disabled = false;
    btn.textContent = 'Retry';
    btn.style.background = 'var(--red)';
    btn.style.borderColor = 'var(--red)';
  }
}

async function triggerClusterAction() {
  const btn = document.getElementById('clusterActionBtn');
  const textSpan = document.getElementById('clusterActionText');
  if (!btn || !textSpan) return;
  
  const actionType = btn.dataset.actionType;
  if (!actionType) return;
  
  btn.disabled = true;
  
  try {
    if (actionType === 'autoconnect') {
      textSpan.textContent = 'Connecting...';
      
      // Auto-heal local storage configuration settings dynamically based on browser location
      const currentHost = window.location.hostname;
      const currentProto = window.location.protocol;
      
      config.nodeBUrl = `${currentProto}//${currentHost}:8000`;
      config.nodeAUrl = `${currentProto}//${currentHost}:8000`;
      
      localStorage.setItem('spark_node_b_url', config.nodeBUrl);
      localStorage.setItem('spark_node_a_url', config.nodeAUrl);
      
      // Sync DOM settings page inputs
      if (document.getElementById('nodeBUrl')) document.getElementById('nodeBUrl').value = config.nodeBUrl;
      if (document.getElementById('nodeAUrl')) document.getElementById('nodeAUrl').value = config.nodeAUrl;
      
      // Attempt immediate diagnostics re-check
      await pollDiagnostics();
    } else if (actionType === 'boot_node_a') {
      textSpan.textContent = 'Booting Node A...';
      const res = await fetch(`${config.nodeBUrl}/node_b/services/boot_node_a`, {
        method: 'POST',
        headers: { 'X-API-Key': config.apiKey }
      });
      if (res.ok) {
        alert('Passwordless SSH boot directive successfully dispatched to Node A! It should come online in a few seconds.');
      } else {
        throw new Error('Failed to dispatch SSH boot instruction.');
      }
    } else if (actionType === 'start_ollama') {
      textSpan.textContent = 'Starting Ollama...';
      const res = await fetch(`${config.nodeBUrl}/node_b/services/start_ollama`, {
        method: 'POST',
        headers: { 'X-API-Key': config.apiKey }
      });
      if (res.ok) {
        alert('Local Windows Ollama background boot command dispatched successfully!');
      } else {
        throw new Error('Failed to initiate local Ollama.');
      }
    }
  } catch (err) {
    console.error('Cluster orchestrator action failed:', err);
    alert(`Orchestration Directive Failed: ${err.message}`);
  } finally {
    // Re-poll diagnostics immediately to update button visual state
    await pollDiagnostics();
  }
}

// ─── 7. NEW AUDIO VOICEOVER & MUSIC GENERATION HANDLERS ─────────────

async function submitVoiceoverJob() {
  const scriptEl = document.getElementById('voiceoverScript');
  const btn = document.getElementById('submitVoiceoverBtn');
  const text = scriptEl.value.trim();
  if (!text) return;
  
  const gpuSelect = document.getElementById('voiceoverGpuSelect');
  const targetGpu = gpuSelect ? gpuSelect.value : 'b1';
  
  const voiceSelect = document.getElementById('voiceoverVoiceSelect');
  const voice = voiceSelect ? voiceSelect.value : 'af_bella';
  
  const speedEl = document.getElementById('voiceoverSpeed');
  const speed = speedEl ? parseFloat(speedEl.value) : 1.0;
  
  const playerContainer = document.getElementById('voiceoverPlayerContainer');
  const player = document.getElementById('voiceoverPlayer');
  
  try {
    scriptEl.disabled = true;
    if (btn) {
      btn.disabled = true;
      btn.textContent = 'Synthesizing...';
    }
    playerContainer.style.display = 'none';
    
    const res = await fetch(`${config.nodeBUrl}/node_b/voiceover/generate`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-API-Key': config.apiKey
      },
      body: JSON.stringify({ text, voice, speed, gpu: targetGpu })
    });
    
    if (!res.ok) throw new Error(`Synthesis failed with status ${res.status}`);
    
    const audioBlob = await res.blob();
    const audioUrl = URL.createObjectURL(audioBlob);
    player.src = audioUrl;
    playerContainer.style.display = 'flex';
    player.play();
  } catch (err) {
    console.error('Voiceover synthesis crashed:', err);
    alert(`Voiceover Synthesis Failed: ${err.message}`);
  } finally {
    scriptEl.disabled = false;
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Synthesize Voiceover';
    }
  }
}

async function submitMusicJob() {
  const promptEl = document.getElementById('musicPrompt');
  const btn = document.getElementById('submitMusicBtn');
  const prompt = promptEl.value.trim();
  if (!prompt) return;
  
  const gpuSelect = document.getElementById('musicGpuSelect');
  const targetGpu = gpuSelect ? gpuSelect.value : 'a0';
  
  const durationEl = document.getElementById('musicDuration');
  const duration = durationEl ? parseInt(durationEl.value) : 10;
  
  const playerContainer = document.getElementById('musicPlayerContainer');
  const player = document.getElementById('musicPlayer');
  
  try {
    promptEl.disabled = true;
    if (btn) {
      btn.disabled = true;
      btn.textContent = 'Generating...';
    }
    playerContainer.style.display = 'none';
    
    const res = await fetch(`${config.nodeBUrl}/node_b/gen/music/t2m`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-API-Key': config.apiKey
      },
      body: JSON.stringify({ prompt, duration, gpu: targetGpu })
    });
    
    if (!res.ok) throw new Error(`Music generation failed with status ${res.status}`);
    
    const audioBlob = await res.blob();
    const audioUrl = URL.createObjectURL(audioBlob);
    player.src = audioUrl;
    playerContainer.style.display = 'flex';
    player.play();
  } catch (err) {
    console.error('Music generation crashed:', err);
    alert(`Music Generation Failed: ${err.message}`);
  } finally {
    promptEl.disabled = false;
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Generate Music Track';
    }
  }
}

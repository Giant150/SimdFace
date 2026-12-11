const byId = id => document.getElementById(id);
const registerForm = byId('register-form');
const registerSubmit = byId('register-submit');
const registerPhoto = byId('register-photo');
const video = byId('camera');
const cameraView = byId('camera-view');
const searchForm = byId('search-form');
const startButton = byId('camera-start');
const captureButton = byId('camera-capture');
const stopButton = byId('camera-stop');
const capture = document.createElement('canvas');
const captureContext = capture.getContext('2d');
const maxPhotoBytes = 64 * 1024 * 1024;
const maxFrameSide = 640;
const frameInterval = 350;
const headers = { 'X-SimdFace-Request': '1' };
let active = null;
let photoPreviewUrl = null;

const cameraSupported = window.isSecureContext && Boolean(navigator.mediaDevices?.getUserMedia);
startButton.disabled = !cameraSupported;
if (!cameraSupported)
  setCameraStatus('failed', '摄像头不可用', window.isSecureContext
    ? '当前浏览器没有提供摄像头接口。'
    : '请通过 HTTPS 或本机 localhost 打开此页面。');

registerForm.addEventListener('submit', async event => {
  event.preventDefault();
  if (registerSubmit.disabled) return;
  const file = registerPhoto.files[0];
  if (!file) return;
  if (file.size > maxPhotoBytes) {
    setRegisterResult('error', '照片过大', '单张照片上限为 64 MiB。');
    return;
  }

  const name = byId('person-name').value.trim();
  if (!name) {
    setRegisterResult('error', '请输入姓名', '姓名不能为空。');
    return;
  }

  registerSubmit.disabled = true;
  setRegisterResult('idle', '正在注册', '正在上传照片并提取人脸特征…');
  const query = new URLSearchParams({
    name,
    backend: byId('register-backend').value,
    score: byId('register-score').value
  });
  const data = new FormData();
  data.append('photo', file, file.name);
  try {
    const result = await post('/api/face/register?' + query, data);
    showRegisterResult(result);
  } catch (error) {
    showRegisterResult(error.result || { Success: false, Message: error.message });
  } finally {
    registerSubmit.disabled = false;
  }
});

registerPhoto.addEventListener('change', () => {
  const file = registerPhoto.files[0];
  if (!file) {
    clearPhotoPreview();
    return;
  }
  showPhotoPreview(file);
});

searchForm.addEventListener('submit', async event => {
  event.preventDefault();
  if (active || !cameraSupported) return;
  const operation = { controller: new AbortController(), stream: null, timer: null };
  active = operation;
  startButton.disabled = true;
  searchForm.querySelectorAll('select, input').forEach(control => { control.disabled = true; });
  stopButton.disabled = false;
  byId('search-result').dataset.state = 'idle';
  setText('identity-name', '识别中…');
  setText('identity-detail', '正在打开摄像头。');
  setCameraStatus('running', '正在打开摄像头', '请允许浏览器访问摄像头。');

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: 'user' }, width: { ideal: 640 }, height: { ideal: 480 } }
    });
    if (active !== operation) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    operation.stream = stream;
    stream.getVideoTracks()[0].addEventListener('ended', () => {
      if (active === operation) {
        finish(operation);
        setCameraStatus('failed', '摄像头已断开', '请重新开始识别。');
      }
    });
    video.srcObject = stream;
    await video.play();
    if (active !== operation) return;
    const scale = Math.min(1, maxFrameSide / Math.max(video.videoWidth, video.videoHeight));
    capture.width = Math.max(1, Math.round(video.videoWidth * scale));
    capture.height = Math.max(1, Math.round(video.videoHeight * scale));
    byId('camera-placeholder').hidden = true;
    captureButton.disabled = false;
    setCameraStatus('running', '正在识别', '请正对镜头，并保持面部清晰可见。');
    await recognizeFrame(operation);
  } catch (error) {
    if (active === operation) {
      finish(operation);
      const detail = {
        NotAllowedError: '请在浏览器中允许此站点访问摄像头。',
        NotFoundError: '未发现可用摄像头。',
        NotReadableError: '摄像头正在被其他应用使用，或当前无法访问。'
      }[error.name] || error.message;
      setCameraStatus('failed', '无法开始识别', detail);
    }
  }
});

captureButton.addEventListener('click', async () => {
  const operation = active;
  if (!operation || video.readyState < 2) return;
  captureButton.disabled = true;
  try {
    const snapshot = document.createElement('canvas');
    snapshot.width = video.videoWidth;
    snapshot.height = video.videoHeight;
    snapshot.getContext('2d').drawImage(video, 0, 0, snapshot.width, snapshot.height);
    const blob = await new Promise(resolve => snapshot.toBlob(resolve, 'image/jpeg', 0.92));
    if (active !== operation) return;
    if (!blob) throw new Error('无法生成摄像头照片，请重试。');

    const photo = new File([blob], 'camera-capture.jpg', { type: 'image/jpeg', lastModified: Date.now() });
    const files = new DataTransfer();
    files.items.add(photo);
    registerPhoto.files = files.files;
    registerPhoto.dispatchEvent(new Event('change', { bubbles: true }));
    setRegisterResult('idle', '照片已载入', '摄像头照片已设置为注册图片，请填写姓名后注册。');
    byId('person-name').focus();
  } catch (error) {
    setRegisterResult('error', '拍照失败', error.message);
  } finally {
    if (active === operation) captureButton.disabled = false;
  }
});

stopButton.addEventListener('click', () => {
  if (!active) return;
  finish(active);
  setCameraStatus('idle', '识别已停止', '可以重新开始识别。');
  byId('search-result').dataset.state = 'idle';
  setText('identity-name', '尚未识别');
  setText('identity-detail', '识别到已注册的人脸后，会在此显示姓名。');
});

window.addEventListener('pagehide', () => { if (active) finish(active); });

async function recognizeFrame(operation) {
  if (active !== operation) return;
  const began = performance.now();
  try {
    if (video.readyState >= 2) {
      captureContext.drawImage(video, 0, 0, capture.width, capture.height);
      const blob = await new Promise(resolve => capture.toBlob(resolve, 'image/jpeg', 0.88));
      if (active !== operation) return;
      if (!blob) throw new Error('无法读取摄像头画面。');
      const parameters = new URLSearchParams({
        backend: byId('search-backend').value,
        score: byId('search-score').value
      });
      const matchThreshold = byId('match-threshold').value.trim();
      if (matchThreshold) parameters.set('threshold', matchThreshold);
      const data = new FormData();
      data.append('frame', blob, 'frame.jpg');
      const result = await post('/api/face/search?' + parameters, data, operation.controller.signal);
      if (active !== operation) return;
      showIdentity(result, Math.round(performance.now() - began));
    }
  } catch (error) {
    if (active !== operation) return;
    byId('search-result').dataset.state = 'error';
    setText('identity-name', '识别请求失败');
    setText('identity-detail', error.message);
    setCameraStatus('failed', '识别遇到问题', '检查照片质量或推理设备后，系统将继续尝试。');
  }
  if (active === operation) {
    const delay = Math.max(80, frameInterval - (performance.now() - began));
    operation.timer = setTimeout(() => { void recognizeFrame(operation); }, delay);
  }
}

function showRegisterResult(result) {
  const success = getField(result, 'success') === true;
  const message = getField(result, 'message') || (success ? '人脸注册完成。' : '注册失败，请检查图片和输入参数。');
  setRegisterResult(success ? 'success' : 'error', success ? '注册成功' : '注册失败', message);
  setText('register-face-count', formatCount(getField(result, 'faceCount')));
  setText('register-elapsed', formatElapsed(getField(result, 'elapsed')));
  setText('register-score-result', formatScore(getField(result, 'score')));
}

function showIdentity(result, latencyMs) {
  const resultPanel = byId('search-result');
  const success = getField(result, 'success') === true;
  const name = getField(result, 'name') || '';
  const message = getField(result, 'message') || '';
  const elapsed = formatElapsed(getField(result, 'elapsed'), latencyMs);
  setText('search-face-count', formatCount(getField(result, 'faceCount')));
  setText('search-elapsed', elapsed);
  setText('search-match-value', formatScore(getField(result, 'threshold')));

  if (!success) {
    resultPanel.dataset.state = 'error';
    setText('identity-name', '本帧识别失败');
    setText('identity-detail', message || '未能从当前画面提取有效人脸。');
    setCameraStatus('failed', '本帧识别失败', message || '请调整位置或光线后重试。');
  } else if (name) {
    resultPanel.dataset.state = 'success';
    setText('identity-name', name);
    setText('identity-detail', message || '已匹配到已注册人员。');
    setCameraStatus('success', '识别成功', '当前人员：' + name);
  } else {
    resultPanel.dataset.state = 'different';
    setText('identity-name', '未找到匹配人员');
    setText('identity-detail', message && message !== '识别为：' ? message : '当前人脸未超过匹配阈值，或尚未注册。');
    setCameraStatus('running', '正在识别', '当前画面未匹配到已注册人员。');
  }
}

async function post(url, data, signal) {
  const response = await fetch(url, { method: 'POST', headers, body: data, signal });
  let result;
  try {
    result = await response.json();
  } catch {
    throw new Error('服务返回了无法解析的结果（HTTP ' + response.status + '）。');
  }
  if (!response.ok) {
    const message = getField(result, 'message') || result?.error?.message ||
      (response.status === 413 ? '上传文件过大。' : '服务请求失败（HTTP ' + response.status + '）。');
    throw new ApiError(message, result);
  }
  if (!result || typeof result !== 'object')
    throw new Error('服务返回了无效的结果格式。');
  return result;
}

class ApiError extends Error {
  constructor(message, result) {
    super(message);
    this.name = 'ApiError';
    this.result = result;
  }
}

function getField(result, name) {
  if (!result || typeof result !== 'object') return undefined;
  const pascalName = name[0].toUpperCase() + name.slice(1);
  return result[name] ?? result[pascalName];
}

function formatCount(value) {
  const count = Number(value);
  return Number.isInteger(count) && count >= 0 ? String(count) : '—';
}

function formatElapsed(value, fallback) {
  const elapsed = Number(value);
  if (Number.isFinite(elapsed) && elapsed >= 0) return elapsed + ' ms';
  return Number.isFinite(fallback) ? fallback + ' ms' : '—';
}

function formatScore(value) {
  const score = Number(value);
  return Number.isFinite(score) && score > 0 ? score.toFixed(3) : '—';
}

function finish(operation) {
  if (active !== operation) return;
  active = null;
  clearTimeout(operation.timer);
  operation.controller.abort();
  operation.stream?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
  byId('camera-placeholder').hidden = false;
  byId('camera-placeholder').textContent = '摄像头已关闭';
  startButton.disabled = !cameraSupported;
  captureButton.disabled = true;
  searchForm.querySelectorAll('select, input').forEach(control => { control.disabled = false; });
  stopButton.disabled = true;
}

function showPhotoPreview(file) {
  clearPhotoPreview();
  photoPreviewUrl = URL.createObjectURL(file);
  byId('register-photo-image').src = photoPreviewUrl;
  byId('register-photo-caption').textContent = file.name;
  byId('register-photo-preview').hidden = false;
}

function clearPhotoPreview() {
  if (photoPreviewUrl) URL.revokeObjectURL(photoPreviewUrl);
  photoPreviewUrl = null;
  byId('register-photo-preview').hidden = true;
  byId('register-photo-image').removeAttribute('src');
  byId('register-photo-caption').textContent = '';
}

function setRegisterResult(state, title, detail) {
  byId('register-result').dataset.state = state;
  setText('register-title-result', title);
  setText('register-detail', detail);
}

function setCameraStatus(state, title, detail) {
  cameraView.dataset.state = state;
  setText('camera-status', title);
  setText('camera-instruction', detail);
}

function setText(id, text) {
  const element = byId(id);
  if (element.textContent !== text) element.textContent = text;
}
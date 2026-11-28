const els = {
  chat: document.getElementById("chat"),
  startBtn: document.getElementById("startBtn"),
  warmupBtn: document.getElementById("warmupBtn"),
  mic: document.getElementById("mic"),
  textInput: document.getElementById("textInput"),
  sendText: document.getElementById("sendText"),
  exportBtn: document.getElementById("exportBtn"),
  tts: document.getElementById("tts"),
  status: document.getElementById("status"),
  position: document.getElementById("position"),
  level: document.getElementById("level"),
  topics: document.getElementById("topics"),
};

let sessionId = null;
let recorder = null;
let chunks = [];
let recording = false;

function setStatus(text, busy = false) {
  els.status.textContent = text;
  els.startBtn.disabled = busy;
}

function setActive(active) {
  els.mic.disabled = !active || recording;
  els.textInput.disabled = !active;
  els.sendText.disabled = !active;
  els.exportBtn.disabled = !active;
}

function clearEmpty() {
  const empty = els.chat.querySelector(".empty");
  if (empty) empty.remove();
}

function addMessage(role, text) {
  clearEmpty();
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  const who = document.createElement("div");
  who.className = "who";
  who.textContent = role === "interviewer" ? "Интервьюер" : "Кандидат";
  const body = document.createElement("div");
  body.textContent = text;
  div.appendChild(who);
  div.appendChild(body);
  els.chat.appendChild(div);
  els.chat.scrollTop = els.chat.scrollHeight;
}

function speak(text) {
  if (!els.tts.checked || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = "ru-RU";
  utterance.rate = 1.0;
  window.speechSynthesis.speak(utterance);
}

function renderTurns(turns) {
  els.chat.innerHTML = "";
  turns.forEach((turn) => addMessage(turn.role, turn.text));
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const data = await response.json();
      detail = data.detail || detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return response.json();
}

async function startSession() {
  setStatus("Создаю сессию и гружу модель…", true);
  setActive(false);
  try {
    const topics = els.topics.value
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean);
    const payload = {
      position: els.position.value || "Data Scientist",
      level: els.level.value,
      topics: topics.length ? topics : ["classic_ml"],
      duration_min: 60,
    };
    const session = await api("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    sessionId = session.id;
    renderTurns(session.turns);
    const last = session.turns.filter((turn) => turn.role === "interviewer").pop();
    if (last) speak(last.text);
    setActive(true);
    setStatus("Интервью начато");
  } catch (error) {
    setStatus(`Ошибка: ${error.message}`, false);
    setActive(false);
    els.startBtn.disabled = false;
  }
}

async function warmup() {
  setStatus("Загружаю модель…", true);
  try {
    const data = await api("/api/warmup", { method: "POST" });
    setStatus(`Модель готова (${data.device})`, false);
  } catch (error) {
    setStatus(`Ошибка загрузки: ${error.message}`, false);
  }
  els.startBtn.disabled = false;
}

async function startRecording() {
  if (!sessionId) return;
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    chunks = [];
    const mimeType = MediaRecorder.isTypeSupported("audio/webm") ? "audio/webm" : "";
    recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    recorder.ondataavailable = (event) => {
      if (event.data.size > 0) chunks.push(event.data);
    };
    recorder.onstop = async () => {
      stream.getTracks().forEach((track) => track.stop());
      const blob = new Blob(chunks, { type: "audio/webm" });
      await sendAudio(blob);
    };
    recorder.start();
    recording = true;
    els.mic.classList.add("recording");
    els.mic.textContent = "⏹ Остановить и отправить";
    els.mic.disabled = false;
    els.textInput.disabled = true;
    setStatus("Записываю…");
  } catch (error) {
    setStatus(`Нет доступа к микрофону: ${error.message}`);
  }
}

function stopRecording() {
  if (!recorder || !recording) return;
  recording = false;
  els.mic.classList.remove("recording");
  els.mic.textContent = "🎙 Записать ответ";
  els.mic.disabled = true;
  els.textInput.disabled = false;
  recorder.stop();
}

async function sendAudio(blob) {
  setStatus("Распознаю и генерирую ответ…");
  const form = new FormData();
  form.append("audio", blob, "turn.webm");
  try {
    const data = await api(`/api/sessions/${sessionId}/turn`, {
      method: "POST",
      body: form,
    });
    addMessage("candidate", data.transcript);
    addMessage("interviewer", data.reply);
    speak(data.reply);
    setStatus("Готово");
  } catch (error) {
    setStatus(`Ошибка: ${error.message}`);
  } finally {
    els.mic.disabled = false;
  }
}

async function sendText() {
  const text = els.textInput.value.trim();
  if (!text || !sessionId) return;
  els.textInput.value = "";
  setStatus("Генерирую ответ…");
  try {
    const data = await api(`/api/sessions/${sessionId}/text`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    addMessage("candidate", data.transcript);
    addMessage("interviewer", data.reply);
    speak(data.reply);
    setStatus("Готово");
  } catch (error) {
    setStatus(`Ошибка: ${error.message}`);
  }
}

els.startBtn.addEventListener("click", startSession);
els.warmupBtn.addEventListener("click", warmup);
els.mic.addEventListener("click", () => {
  if (recording) stopRecording();
  else startRecording();
});
els.sendText.addEventListener("click", sendText);
els.textInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") sendText();
});
els.exportBtn.addEventListener("click", async () => {
  if (!sessionId) return;
  try {
    const response = await fetch(`/api/sessions/${sessionId}/export`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `interview_${sessionId}.json`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    setStatus("Сценарий сохранён в файл");
  } catch (error) {
    setStatus(`Ошибка экспорта: ${error.message}`);
  }
});

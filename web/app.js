// AI Tutor web client. Talks to the FastAPI backend at the same origin.

// --- Tabs -------------------------------------------------------------------
document.querySelectorAll(".tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`panel-${tab.dataset.panel}`).classList.add("active");
  });
});

// --- Health indicator ---------------------------------------------------------
async function refreshHealth() {
  const dot = document.getElementById("health-dot");
  const text = document.getElementById("health-text");
  try {
    const res = await fetch("/health");
    const body = await res.json();
    const circuits = Object.entries(body.circuits);
    const open = circuits.filter(([, s]) => s !== "closed");
    dot.className = open.length ? "dot bad" : "dot ok";
    text.textContent = circuits.length
      ? circuits.map(([p, s]) => `${p}: ${s}`).join(" · ")
      : "gateway ready";
  } catch {
    dot.className = "dot bad";
    text.textContent = "backend unreachable";
  }
}
refreshHealth();
setInterval(refreshHealth, 10_000);

// --- Chat (SSE over POST via fetch stream) -----------------------------------
const chatLog = document.getElementById("chat-log");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const chatSend = document.getElementById("chat-send");
// Threads the conversation through the backend's checkpointer so follow-up
// questions see prior turns; persisted per-tab so a reload keeps context.
let chatThreadId = sessionStorage.getItem("chatThreadId");

function addMessage(role, content = "") {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = content;
  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
  return div;
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const message = chatInput.value.trim();
  if (!message) return;
  chatInput.value = "";
  chatSend.disabled = true;
  addMessage("user", message);
  const reply = addMessage("assistant");

  try {
    const res = await fetch("/tutor/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, thread_id: chatThreadId }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      // Normalize CRLF (sse-starlette emits \r\n) so frame/line splits work.
      buffer += decoder.decode(value, { stream: true }).replaceAll("\r\n", "\n");
      // SSE frames are separated by a blank line.
      const frames = buffer.split("\n\n");
      buffer = frames.pop();
      for (const frame of frames) {
        let event = "message";
        const dataLines = [];
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLines.push(line.slice(5).replace(/^ /, ""));
        }
        const data = dataLines.join("\n");
        if (event === "thread") {
          chatThreadId = data;
          sessionStorage.setItem("chatThreadId", data);
        } else if (event === "token") {
          reply.textContent += data;
          chatLog.scrollTop = chatLog.scrollHeight;
        } else if (event === "error") {
          addMessage("error", data);
        }
      }
    }
  } catch (err) {
    addMessage("error", String(err));
  } finally {
    if (!reply.textContent) reply.remove();
    chatSend.disabled = false;
    refreshHealth();
  }
});

chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    chatForm.requestSubmit();
  }
});

// --- Hints ---------------------------------------------------------------------
document.getElementById("hints-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const button = e.target.querySelector("button");
  const output = document.getElementById("hints-output");
  output.innerHTML = '<div class="spinner">Thinking…</div>';
  button.disabled = true;
  try {
    const body = {
      question: document.getElementById("hints-question").value,
      student_attempt: document.getElementById("hints-attempt").value || null,
    };
    const data = await postJSON("/tutor/hints", body);
    output.innerHTML = "";
    data.hints.forEach((hint, i) => {
      const li = document.createElement("li");
      li.textContent = `Hint ${i + 1}: ${hint}`;
      output.appendChild(li);
    });
  } catch (err) {
    output.innerHTML = `<div class="error-box">${escapeHtml(String(err))}</div>`;
  } finally {
    button.disabled = false;
    refreshHealth();
  }
});

// --- Solution --------------------------------------------------------------------
document.getElementById("solution-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const button = e.target.querySelector("button");
  const output = document.getElementById("solution-output");
  output.innerHTML = '<div class="spinner">Working through it…</div>';
  button.disabled = true;
  try {
    const body = { question: document.getElementById("solution-question").value };
    const data = await postJSON("/tutor/solution", body);
    output.innerHTML = "";
    output.appendChild(card("Approach", data.overview));
    data.steps.forEach((step, i) => output.appendChild(card(`Step ${i + 1}`, step)));
    output.appendChild(card("Final answer", data.final_answer, "answer"));
  } catch (err) {
    output.innerHTML = `<div class="error-box">${escapeHtml(String(err))}</div>`;
  } finally {
    button.disabled = false;
    refreshHealth();
  }
});

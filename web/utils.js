// Generic, reusable helpers shared across the web client.

async function postJSON(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      detail = (await res.json()).detail ?? detail;
    } catch { /* keep status text */ }
    throw new Error(detail);
  }
  return res.json();
}

function card(title, text, extra = "") {
  const div = document.createElement("div");
  div.className = `card ${extra}`.trim();
  const h = document.createElement("h3");
  h.textContent = title;
  const p = document.createElement("div");
  p.textContent = text;
  div.append(h, p);
  return div;
}

function escapeHtml(s) {
  const div = document.createElement("div");
  div.textContent = s;
  return div.innerHTML;
}

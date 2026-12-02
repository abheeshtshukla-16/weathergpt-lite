// Minimal chat client: sends {message, context} to /api/chat, renders the reply.
// The server is stateless. The conversation memory ("context") lives here and is sent back each turn.

const chat = document.getElementById("chat");
const form = document.getElementById("form");
const input = document.getElementById("input");
const send = document.getElementById("send");
const chips = document.getElementById("chips");
const showTrace = document.getElementById("showTrace");

let context = {};

const STARTERS = [
  "Will it rain in Mumbai tomorrow?",
  "What does an orange alert mean?",
  "Forecast for Delhi this week",
  "What to do during a cyclone?",
  "How hot is it in Jaipur?",
];

function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}

function scrollDown() {
  chat.scrollTop = chat.scrollHeight;
}

function renderChips(list) {
  chips.innerHTML = "";
  (list && list.length ? list : STARTERS).forEach((q) => {
    const b = el("button", "chip", q);
    b.type = "button";
    b.onclick = () => ask(q);
    chips.appendChild(b);
  });
}

function traceRows(t) {
  const rows = [];
  rows.push(["Normalised", t.normalized]);
  if (t.intent) {
    const conf = t.intent.confidence == null ? "from context" : `${Math.round(t.intent.confidence * 100)}%`;
    const alts = (t.intent.top3 || []).slice(1).map((x) => `${x.intent} ${Math.round(x.p * 100)}%`).join(", ");
    rows.push(["Intent", `${t.intent.intent} (${conf})${alts ? " · next: " + alts : ""}`]);
  }
  if (t.route) rows.push(["Route", t.route]);
  if (t.entities) {
    rows.push(["Place", `${t.entities.place} via ${t.entities.place_method} [${t.entities.coordinates}]`]);
    rows.push(["Date", t.entities.date]);
  }
  if (t.retrieval) {
    rows.push([
      `Retrieval (${t.retrieval.method})`,
      t.retrieval.top3.map((r) => `${r.id} ${r.score}`).join(" · ") + `  (threshold ${t.retrieval.threshold})`,
    ]);
  }
  if (t.error) rows.push(["Error", t.error]);
  return rows;
}

function addUser(text) {
  chat.appendChild(el("div", "msg user", text));
  scrollDown();
}

function addBot(data) {
  const box = el("div", "msg bot");
  if (data.title) box.appendChild(el("div", "title", data.title));
  box.appendChild(el("div", "text", data.answer));
  if (data.source) box.appendChild(el("div", "source", "Source: " + data.source));
  if (data.trace) {
    const det = el("details");
    det.appendChild(el("summary", null, "How I answered"));
    const ul = el("ul", "trace");
    traceRows(data.trace).forEach(([k, v]) => {
      const li = el("li");
      li.appendChild(el("b", null, k));
      li.appendChild(el("code", null, v));
      ul.appendChild(li);
    });
    det.appendChild(ul);
    box.appendChild(det);
  }
  chat.appendChild(box);
  scrollDown();
}

async function ask(text) {
  text = text.trim();
  if (!text) return;
  addUser(text);
  input.value = "";
  send.disabled = true;
  const typing = el("div", "msg bot typing");
  typing.appendChild(el("div", "text", "Thinking…"));
  chat.appendChild(typing);
  scrollDown();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, context }),
    });
    if (!res.ok) throw new Error(`Server error ${res.status}`);
    const data = await res.json();
    context = data.context || {};
    typing.remove();
    addBot(data);
    renderChips(data.followups);
  } catch (err) {
    typing.remove();
    addBot({ answer: "Couldn't reach the server. Is the backend running?\n(" + err.message + ")" });
  } finally {
    send.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  ask(input.value);
});

showTrace.addEventListener("change", () => {
  document.body.classList.toggle("hide-trace", !showTrace.checked);
});

addBot({
  answer:
    "Hi! I'm WeatherGPT Lite. Ask me about live weather in any city (rain, temperature, wind, forecast), " +
    "or about weather alerts, cyclones, heatwaves, floods and safety.",
});
renderChips();
input.focus();

"""Chat UI for your personal SLM (Flask + plain HTML/CSS/JS, no Streamlit).

Put this file next to model.py and your trained .pt file, then run:
    pip install flask torch
    python app.py
and open http://127.0.0.1:5000
"""
import glob
import os
import re
import sys
import threading
import uuid

import torch
from flask import Flask, Response, jsonify, request, session

from model import ask, load_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else (glob.glob(os.path.join(HERE, "*.pt")) or [None])[0]
if path is None:
    sys.exit("No .pt model file found next to app.py")

device = "cuda" if torch.cuda.is_available() else "cpu"
net, stoi, chars = load_checkpoint(path, device)
meta = torch.load(path, map_location="cpu")
BOT_NAME = meta.get("name", "SLM")
OWNER = meta.get("owner", "you")
FIRST = OWNER.split()[0] if OWNER.strip() else "me"
lock = threading.Lock()
sessions = {}
MAX_HISTORY = 10
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(24)

_NAME_PATTERNS = [
    re.compile(r"\bmy name is\s+([A-Za-z][A-Za-z\s'-]{0,40}?)(?:[.!?,]|$)", re.IGNORECASE),
    re.compile(r"\bcall me\s+([A-Za-z][A-Za-z\s'-]{0,40}?)(?:[.!?,]|$)", re.IGNORECASE),
    re.compile(r"^(?:i am|i'm)\s+([A-Za-z][A-Za-z\s'-]{0,40}?)(?:[.!?,]|$)", re.IGNORECASE),
]
_ASK_NAME_RE = re.compile(
    r"\b(what is my name|what's my name|whats my name|who am i|do you know my name|tell me my name)\b",
    re.IGNORECASE,
)


def _get_session_memory():
    """Return the per-session memory dict (must be called under lock)."""
    sid = session.get("sid")
    if not sid:
        sid = uuid.uuid4().hex
        session["sid"] = sid
    return sessions.setdefault(sid, {"history": [], "facts": {}})


def _extract_user_name(text):
    for pat in _NAME_PATTERNS:
        m = pat.search(text.strip())
        if m:
            return m.group(1).strip()
    return None

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__BOT__</title>
<style>
  :root{
    --bg:#0f1220; --panel:#171a2b; --panel2:#1e2238; --text:#e8eaf6; --muted:#8e94b8;
    --accent:#7c5cff; --accent2:#4cc9f0; --user:#7c5cff; --bot:#232843; --border:#2a2f4d;
  }
  body.light{
    --bg:#f3f4fb; --panel:#ffffff; --panel2:#f0f1fa; --text:#1b1e33; --muted:#6a6f92;
    --bot:#eceefa; --border:#dcdff2;
  }
  *{box-sizing:border-box}
  html,body{height:100%;margin:0}
  body{background:var(--bg);color:var(--text);font-family:Inter,system-ui,Segoe UI,Roboto,sans-serif;
       display:flex;align-items:center;justify-content:center;transition:background .2s}
  .app{width:min(820px,100%);height:min(900px,100vh);display:flex;flex-direction:column;
       background:var(--panel);border:1px solid var(--border);border-radius:18px;overflow:hidden;
       box-shadow:0 20px 60px rgba(0,0,0,.35)}
  @media (max-width:840px){.app{border-radius:0;border:none}}
  header{display:flex;align-items:center;gap:12px;padding:14px 18px;border-bottom:1px solid var(--border);
         background:linear-gradient(90deg,rgba(124,92,255,.18),rgba(76,201,240,.10))}
  .logo{width:40px;height:40px;border-radius:12px;display:grid;place-items:center;font-weight:700;color:#fff;
        background:linear-gradient(135deg,var(--accent),var(--accent2))}
  .title{font-weight:650;font-size:16px}
  .sub{font-size:12px;color:var(--muted);display:flex;align-items:center;gap:6px}
  .dot{width:8px;height:8px;border-radius:50%;background:#3ddc97;display:inline-block}
  .spacer{flex:1}
  .iconbtn{background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:10px;
           padding:7px 11px;cursor:pointer;font-size:13px}
  .iconbtn:hover{border-color:var(--accent)}
  #chat{flex:1;overflow-y:auto;padding:20px 18px;display:flex;flex-direction:column;gap:14px;scroll-behavior:smooth}
  .row{display:flex;gap:10px;max-width:100%;animation:pop .18s ease-out}
  .row.user{justify-content:flex-end}
  .avatar{width:32px;height:32px;flex:none;border-radius:50%;display:grid;place-items:center;font-size:13px;font-weight:700;color:#fff;
          background:linear-gradient(135deg,var(--accent),var(--accent2))}
  .bubble{max-width:75%;padding:10px 14px;border-radius:16px;line-height:1.5;font-size:15px;white-space:pre-wrap;word-wrap:break-word}
  .bot .bubble{background:var(--bot);border-top-left-radius:4px}
  .user .bubble{background:var(--user);color:#fff;border-top-right-radius:4px}
  .time{font-size:11px;color:var(--muted);margin-top:4px}
  .user .time{text-align:right}
  .typing .bubble{display:flex;gap:5px;align-items:center;padding:14px}
  .typing span{width:7px;height:7px;border-radius:50%;background:var(--muted);animation:blink 1.2s infinite}
  .typing span:nth-child(2){animation-delay:.2s}.typing span:nth-child(3){animation-delay:.4s}
  @keyframes blink{0%,80%,100%{opacity:.25;transform:translateY(0)}40%{opacity:1;transform:translateY(-3px)}}
  @keyframes pop{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
  .chips{display:flex;flex-wrap:wrap;gap:8px;padding:0 18px 10px}
  .chip{background:var(--panel2);border:1px solid var(--border);color:var(--text);border-radius:999px;
        padding:7px 13px;font-size:13px;cursor:pointer}
  .chip:hover{border-color:var(--accent);color:var(--accent)}
  .settings{display:none;padding:10px 18px;border-top:1px solid var(--border);background:var(--panel2);
            font-size:13px;color:var(--muted);align-items:center;gap:12px}
  .settings.open{display:flex}
  .settings input{accent-color:var(--accent);flex:1;max-width:220px}
  form{display:flex;gap:10px;padding:14px 18px;border-top:1px solid var(--border);background:var(--panel)}
  #q{flex:1;background:var(--panel2);color:var(--text);border:1px solid var(--border);border-radius:12px;
     padding:12px 14px;font-size:15px;outline:none}
  #q:focus{border-color:var(--accent)}
  #send{background:linear-gradient(135deg,var(--accent),var(--accent2));border:none;color:#fff;font-weight:600;
        border-radius:12px;padding:0 20px;cursor:pointer;font-size:15px}
  #send:disabled{opacity:.5;cursor:not-allowed}
  .foot{text-align:center;font-size:11px;color:var(--muted);padding:0 0 10px}
</style>
</head>
<body>
<div class="app">
  <header>
    <div class="logo">__INITIAL__</div>
    <div>
      <div class="title">__BOT__</div>
      <div class="sub"><span class="dot"></span> small language model built from scratch for __OWNER__</div>
    </div>
    <div class="spacer"></div>
    <button class="iconbtn" id="gear" title="Settings">⚙ Settings</button>
    <button class="iconbtn" id="theme" title="Toggle theme">🌓</button>
    <button class="iconbtn" id="clear" title="Clear chat">Clear</button>
  </header>

  <div class="settings" id="settings">
    <label for="temp">Creativity (temperature)</label>
    <input type="range" id="temp" min="0.1" max="1.2" step="0.1" value="0.2">
    <span id="tempv">0.2</span>
  </div>

  <div id="chat"></div>
  <div class="chips" id="chips"></div>

  <form id="form" autocomplete="off">
    <input id="q" placeholder="Ask me about __FIRST__..." maxlength="200" autofocus>
    <button id="send" type="submit">Send</button>
  </form>
  <div class="foot">A tiny model trained only on facts about __FIRST__. It can be wrong or off-topic.</div>
</div>

<script>
const BOT = "__BOT__", FIRST = "__FIRST__";
const chat = document.getElementById("chat"), form = document.getElementById("form"),
      q = document.getElementById("q"), send = document.getElementById("send"),
      chips = document.getElementById("chips");
const SUGGESTIONS = ["what is your name?", "who created you?", "tell me about " + FIRST,
  "where does " + FIRST + " live?", "what are " + FIRST + "'s hobbies?", "what is " + FIRST + "'s favorite food?"];

function now(){ return new Date().toLocaleTimeString([], {hour:"2-digit", minute:"2-digit"}); }

function addMsg(who, text){
  const row = document.createElement("div"); row.className = "row " + who;
  const body = document.createElement("div");
  const bubble = document.createElement("div"); bubble.className = "bubble"; bubble.textContent = text;
  const t = document.createElement("div"); t.className = "time"; t.textContent = now();
  body.appendChild(bubble); body.appendChild(t);
  if (who === "bot"){
    const av = document.createElement("div"); av.className = "avatar"; av.textContent = BOT[0].toUpperCase();
    row.appendChild(av);
  }
  row.appendChild(body); chat.appendChild(row); chat.scrollTop = chat.scrollHeight;
  return row;
}

function typing(){
  const row = document.createElement("div"); row.className = "row bot typing";
  row.innerHTML = '<div class="avatar">' + BOT[0].toUpperCase() + '</div><div class="bubble"><span></span><span></span><span></span></div>';
  chat.appendChild(row); chat.scrollTop = chat.scrollHeight; return row;
}

async function ask(text){
  text = text.trim(); if (!text) return;
  chips.style.display = "none";
  addMsg("user", text); q.value = ""; send.disabled = true;
  const t = typing();
  try{
    const r = await fetch("/api/ask", {method:"POST", headers:{"Content-Type":"application/json"},
      body: JSON.stringify({question:text, temperature: parseFloat(document.getElementById("temp").value)})});
    const data = await r.json();
    t.remove();
    addMsg("bot", data.answer || data.error || "(no answer)");
  }catch(e){
    t.remove(); addMsg("bot", "Could not reach the server. Is app.py still running?");
  }
  send.disabled = false; q.focus();
}

function greet(){
  addMsg("bot", "Hi! I am " + BOT + ". Ask me anything about " + FIRST + ".");
  chips.style.display = "flex";
}

SUGGESTIONS.forEach(s => { const c = document.createElement("button"); c.type = "button"; c.className = "chip";
  c.textContent = s; c.onclick = () => ask(s); chips.appendChild(c); });

form.addEventListener("submit", e => { e.preventDefault(); ask(q.value); });
document.getElementById("clear").onclick = async () => {
  try{ await fetch("/api/clear", {method:"POST"}); }catch(e){}
  chat.innerHTML = ""; greet();
};
document.getElementById("gear").onclick = () => document.getElementById("settings").classList.toggle("open");
document.getElementById("temp").oninput = e => document.getElementById("tempv").textContent = e.target.value;
document.getElementById("theme").onclick = () => {
  document.body.classList.toggle("light");
  try{ localStorage.setItem("theme", document.body.classList.contains("light") ? "light" : "dark"); }catch(e){}
};
try{ if (localStorage.getItem("theme") === "light") document.body.classList.add("light"); }catch(e){}
greet();
</script>
</body>
</html>
"""


@app.get("/")
def index():
    html = (PAGE.replace("__BOT__", BOT_NAME)
                .replace("__OWNER__", OWNER)
                .replace("__FIRST__", FIRST)
                .replace("__INITIAL__", BOT_NAME[:1].upper()))
    return Response(html, mimetype="text/html")


@app.post("/api/ask")
def api_ask():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()[:200]
    if not question:
        return jsonify(error="Please type a question."), 400
    try:
        temperature = min(max(float(data.get("temperature", 0.2)), 0.05), 1.5)
    except (TypeError, ValueError):
        temperature = 0.2
    with lock:
        mem = _get_session_memory()
        history = mem["history"]
        facts = mem["facts"]

        detected_name = _extract_user_name(question)
        if detected_name:
            facts["user_name"] = detected_name
            final_answer = f"Nice to meet you, {detected_name}! I'll remember your name."
        elif _ASK_NAME_RE.search(question):
            if "user_name" in facts:
                final_answer = f"Your name is {facts['user_name']}."
            else:
                final_answer = "You haven't told me your name yet."
        else:
            answer = ask(net, stoi, chars, question, device, temperature=temperature, history=history)
            final_answer = answer or "I don't know that one yet."

        history.append((question, final_answer))
        if len(history) > MAX_HISTORY:
            del history[:-MAX_HISTORY]
    return jsonify(answer=final_answer)


@app.post("/api/clear")
def api_clear():
    with lock:
        mem = _get_session_memory()
        mem["history"].clear()
        mem["facts"].clear()
    return jsonify(ok=True)


if __name__ == "__main__":
    print(f"Loaded {os.path.basename(path)} on {device}")
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(host="127.0.0.1", port=5000, debug=False)

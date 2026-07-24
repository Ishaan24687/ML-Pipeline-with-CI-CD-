import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from newsclf import config

# Class labels in the order the model emits them (sklearn sorts categories).
NAMES = sorted(config.CATEGORIES)

app = FastAPI(title="newsclf")

_model = None


def get_model():
    """Load the persisted pipeline lazily so the app can start without one."""
    global _model
    if _model is None:
        if not config.MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"No model at {config.MODEL_PATH}. Run `python -m newsclf.train`.",
            )
        _model = joblib.load(config.MODEL_PATH)
    return _model


class In(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok", "model_present": config.MODEL_PATH.exists()}


@app.post("/predict")
def predict(body: In):
    model = get_model()
    idx = int(model.predict([body.text])[0])
    result = {"category": NAMES[idx]}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([body.text])[0]
        result["scores"] = sorted(
            ({"category": n, "confidence": float(p)} for n, p in zip(NAMES, probs)),
            key=lambda s: s["confidence"],
            reverse=True,
        )
    return result


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>newsclf</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body {
    font: 15px/1.5 system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    max-width: 680px; margin: 3rem auto; padding: 0 1.25rem;
    color: #1a1a2e; background: #fafafc;
  }
  @media (prefers-color-scheme: dark) {
    body { color: #e6e6ef; background: #14141c; }
    textarea, .bar-track { background: #20202c !important; border-color: #33333f !important; }
  }
  h1 { font-size: 1.4rem; margin: 0 0 .25rem; }
  p.sub { margin: 0 0 1.5rem; opacity: .65; }
  textarea {
    width: 100%; min-height: 150px; padding: .75rem; border-radius: 10px;
    border: 1px solid #d0d0dc; background: #fff; color: inherit; resize: vertical;
    font: inherit;
  }
  .row { display: flex; gap: .75rem; align-items: center; margin: .9rem 0; flex-wrap: wrap; }
  button {
    background: #4f46e5; color: #fff; border: 0; border-radius: 10px;
    padding: .6rem 1.3rem; font: inherit; font-weight: 600; cursor: pointer;
  }
  button:disabled { opacity: .5; cursor: default; }
  .chips button { background: transparent; color: inherit; border: 1px solid #c8c8d4; font-weight: 400; padding: .35rem .7rem; font-size: .85rem; }
  .top { font-size: 1.15rem; font-weight: 700; margin: 1.25rem 0 .75rem; }
  .top span { color: #4f46e5; }
  .bar { margin: .5rem 0; }
  .bar-head { display: flex; justify-content: space-between; font-size: .85rem; margin-bottom: .2rem; }
  .bar-track { background: #ececf3; border: 1px solid #e2e2ea; border-radius: 6px; height: 12px; overflow: hidden; }
  .bar-fill { height: 100%; background: #4f46e5; border-radius: 6px 0 0 6px; transition: width .25s; }
  .err { color: #dc2626; margin-top: 1rem; }
  footer { margin-top: 2.5rem; font-size: .8rem; opacity: .55; }
  code { background: rgba(127,127,127,.15); padding: .1rem .35rem; border-radius: 5px; }
</style>
</head>
<body>
  <h1>newsclf</h1>
  <p class="sub">TF-IDF + Logistic Regression &middot; 20 Newsgroups (4 categories)</p>

  <textarea id="text" placeholder="Paste a news snippet, e.g. 'NASA launches a rocket into orbit'..."></textarea>
  <div class="row">
    <button id="go">Classify</button>
    <div class="chips" id="chips"></div>
  </div>

  <div id="out"></div>

  <footer>
    API: <code>POST /predict</code> &middot; <code>GET /health</code> &middot;
    <a href="/docs">interactive docs</a>
  </footer>

<script>
const samples = [
  "NASA launches a rocket into orbit around the moon",
  "The team scored in overtime to win the cup",
  "New GPU driver improves 3D rendering performance",
  "Diplomats met to discuss the conflict in the region",
];
const chips = document.getElementById("chips");
samples.forEach(s => {
  const b = document.createElement("button");
  b.textContent = s.slice(0, 24) + "…";
  b.title = s;
  b.onclick = () => { document.getElementById("text").value = s; classify(); };
  chips.appendChild(b);
});

const go = document.getElementById("go");
const out = document.getElementById("out");
go.onclick = classify;

async function classify() {
  const text = document.getElementById("text").value.trim();
  if (!text) { out.innerHTML = ''; return; }
  go.disabled = true; out.innerHTML = "<p class='sub'>classifying…</p>";
  try {
    const r = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!r.ok) {
      const e = await r.json().catch(() => ({}));
      throw new Error(e.detail || ("HTTP " + r.status));
    }
    render(await r.json());
  } catch (err) {
    out.innerHTML = "<p class='err'>" + err.message + "</p>";
  } finally {
    go.disabled = false;
  }
}

function render(data) {
  let html = "<div class='top'>Predicted: <span>" + data.category + "</span></div>";
  (data.scores || []).forEach(s => {
    const pct = (s.confidence * 100).toFixed(1);
    html += "<div class='bar'>"
      + "<div class='bar-head'><span>" + s.category + "</span><span>" + pct + "%</span></div>"
      + "<div class='bar-track'><div class='bar-fill' style='width:" + pct + "%'></div></div>"
      + "</div>";
  });
  out.innerHTML = html;
}
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    return INDEX_HTML

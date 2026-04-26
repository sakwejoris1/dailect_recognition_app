from flask import Flask, request, jsonify, render_template_string
import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

#  Training Data 
# Mungaka phonetic approximations are what Google STT actually outputs when
# it hears Mungaka through an en-US model. Both the true orthography AND
# the approximate romanisations are included so the classifier catches both.

data = {
    "text": [
        #  FAN ON 
        "turn on the fan", "start the fan", "switch on fan", "fan on",
        "please turn on fan", "fan start", "start fan", "power on fan",
        "fan power on", "put on the fan", "activate fan", "fan go",
        # True Mungaka
        "tɔ̀ fan náà", "tɔ̀ fan, jɔ̀", "tɔ̀ fan", "bɛ́ fan",
        # Phonetic approximations (what Google STT hears)
        "to fan na", "to fan", "be fan", "toh fan nah", "toh fan",
        "beh fan", "to fan jo", "turn on fan na",

        #  FAN OFF 
        "turn off the fan", "stop the fan", "switch off fan", "fan off",
        "please turn off fan", "fan stop", "stop fan", "power off fan",
        "fan power off", "put off the fan", "deactivate fan", "fan stop now",
        # True Mungaka
        "bɔ̀ fan náà", "bɔ̀ fan, jɔ̀", "bɔ̀ fan", "ŋgɛ́ fan",
        # Phonetic approximations
        "bo fan na", "bo fan", "nge fan", "boh fan nah", "boh fan",
        "ngeh fan", "bo fan jo", "turn off fan na",

        #  LIGHT ON 
        "turn on the light", "switch on light", "light on", "put on the light",
        "please turn on the light", "light start", "lights on", "power on light",
        "turn on lights", "illuminate", "light go", "brightness on",
        # True Mungaka
        "tɔ̀ nkɔ́m náà", "tɔ̀ light náà", "tɔ̀ nkɔ́m", "bɛ́ nkɔ́m",
        # Phonetic approximations
        "to nkom na", "to nkom", "be nkom", "toh nkom nah", "toh nkom",
        "beh nkom", "to light na", "turn on light na", "nkom on",

        #  LIGHT OFF 
        "turn off the light", "switch off light", "light off", "put off the light",
        "please turn off the light", "light stop", "lights off", "power off light",
        "turn off lights", "darkness", "light go off", "brightness off",
        # True Mungaka
        "bɔ̀ nkɔ́m náà", "bɔ̀ light náà", "bɔ̀ nkɔ́m", "ŋgɛ́ nkɔ́m",
        # Phonetic approximations
        "bo nkom na", "bo nkom", "nge nkom", "boh nkom nah", "boh nkom",
        "ngeh nkom", "bo light na", "turn off light na", "nkom off",
    ],
    "label": [
        *["FAN_ON"]    * 24,
        *["FAN_OFF"]   * 24,
        *["LIGHT_ON"]  * 25,
        *["LIGHT_OFF"] * 25,
    ]
}

#  Keyword Fallback Rules ─
# If the ML model confidence is too low, these keyword rules catch obvious cases.
# Each rule: (required_keywords, forbidden_keywords, label)
KEYWORD_RULES = [
    # fan on
    ({"fan"}, {"off", "stop", "bo", "boh", "nge", "ngeh"}, "FAN_ON"),
    # fan off
    ({"fan"}, {"on", "start", "to", "toh", "be", "beh"}, "FAN_OFF"),
    # light on — English words
    ({"light"}, {"off", "stop", "bo", "boh", "nge", "ngeh"}, "LIGHT_ON"),
    ({"lights"}, {"off", "stop"}, "LIGHT_ON"),
    # light off
    ({"light"}, {"on", "start", "to", "toh", "be", "beh"}, "LIGHT_OFF"),
    ({"lights"}, {"on", "start"}, "LIGHT_OFF"),
    ({"nkom"}, {"off", "bo", "boh", "nge", "ngeh"}, "LIGHT_ON"),

    ({"nkom"}, {"on", "to", "toh", "be", "beh"}, "LIGHT_OFF"),
]

def keyword_fallback(text: str):
    """Simple keyword matching when ML confidence is low."""
    words = set(re.findall(r"[a-zɔɛŋ]+", text.lower()))
    for required, forbidden, label in KEYWORD_RULES:
        if required.issubset(words) and not forbidden.intersection(words):
            return label
    return None

#  Model Training ─
def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df = pd.DataFrame(data)
assert len(df) == len(data["label"]), "Label count mismatch!"

vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
X = vectorizer.fit_transform(df["text"].apply(normalize_text))
model = LogisticRegression(max_iter=1000, C=2.0)
model.fit(X, df["label"])
print(f"✓ Model trained on {len(df)} examples across {len(df['label'].unique())} classes")

COMMAND_MAP = {"FAN_ON": "F1", "FAN_OFF": "F0", "LIGHT_ON": "L1", "LIGHT_OFF": "L0"}
CONFIDENCE_THRESHOLD = 0.45   # lowered — keyword fallback handles edge cases

def predict_command(text: str):
    norm  = normalize_text(text)
    vec   = vectorizer.transform([norm])
    proba = model.predict_proba(vec)[0]
    idx   = proba.argmax()
    conf  = proba[idx]

    if conf >= CONFIDENCE_THRESHOLD:
        label = model.classes_[idx]
    else:
        # Try keyword fallback before giving up
        label = keyword_fallback(norm) or "UNKNOWN"

    return label, round(float(conf), 3)

#  HTML Interface ─
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Voice Control</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', sans-serif;
    background: #0f0f13;
    color: #e8e8f0;
    min-height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 2rem 1rem;
  }
  h1 {
    font-size: 0.85rem;
    font-weight: 500;
    letter-spacing: 0.1em;
    color: #a0a0c0;
    margin-bottom: 0.5rem;
    text-transform: uppercase;
  }
  .subtitle {
    font-size: 0.72rem;
    color: #505080;
    margin-bottom: 2rem;
    letter-spacing: 0.04em;
  }
  /* language toggle */
  .lang-toggle {
    display: flex;
    gap: 8px;
    margin-bottom: 1.8rem;
  }
  .lang-btn {
    padding: 6px 16px;
    border-radius: 20px;
    border: 1px solid #2a2a4a;
    background: #1a1a2e;
    color: #6060a0;
    font-size: 0.78rem;
    cursor: pointer;
    transition: all 0.2s;
    letter-spacing: 0.04em;
  }
  .lang-btn.active {
    border-color: #6c6cff;
    color: #c0c0ff;
    background: #22224a;
  }
  /* mic */
  .mic-btn {
    width: 110px; height: 110px;
    border-radius: 50%;
    border: 2px solid #3a3a5c;
    background: #1a1a2e;
    cursor: pointer;
    display: flex; align-items: center; justify-content: center;
    transition: all 0.2s;
    margin-bottom: 1.5rem;
  }
  .mic-btn:hover { border-color: #6c6cff; }
  .mic-btn.listening {
    border-color: #ff4466;
    animation: pulse 1.2s infinite;
  }
  .mic-btn svg { width: 40px; height: 40px; fill: #6c6cff; transition: fill 0.2s; }
  .mic-btn.listening svg { fill: #ff4466; }
  @keyframes pulse {
    0%,100% { box-shadow: 0 0 0 0 rgba(255,68,102,0.3); }
    50%      { box-shadow: 0 0 0 18px rgba(255,68,102,0); }
  }
  .status {
    font-size: 0.85rem;
    color: #6060a0;
    margin-bottom: 0.6rem;
    min-height: 1.2rem;
    text-align: center;
  }
  .heard {
    font-size: 0.9rem;
    color: #c0c0e0;
    margin-bottom: 1.5rem;
    min-height: 1.4rem;
    text-align: center;
    font-style: italic;
    padding: 0 1rem;
  }
  .result-card {
    width: 100%; max-width: 320px;
    background: #1a1a2e;
    border: 1px solid #2a2a4a;
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
    min-height: 80px;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    gap: 6px;
  }
  .command-label {
    font-size: 1.5rem;
    font-weight: 600;
    letter-spacing: 0.04em;
  }
  .command-label.fan-on    { color: #4fc3f7; }
  .command-label.fan-off   { color: #90a4ae; }
  .command-label.light-on  { color: #fff176; }
  .command-label.light-off { color: #78909c; }
  .command-label.unknown   { color: #ef5350; }
  .command-code { font-size: 0.8rem; color: #505080; font-family: monospace; letter-spacing: 0.1em; }
  .confidence   { font-size: 0.75rem; color: #404070; }
  .devices {
    display: grid; grid-template-columns: 1fr 1fr;
    gap: 10px; width: 100%; max-width: 320px;
    margin-top: 1.5rem;
  }
  .device {
    background: #1a1a2e;
    border: 1px solid #2a2a4a;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    transition: border-color 0.3s;
  }
  .device.active { border-color: #6c6cff44; }
  .device-icon  { font-size: 1.8rem; margin-bottom: 6px; }
  .device-name  { font-size: 0.75rem; color: #6060a0; text-transform: uppercase; letter-spacing: 0.08em; }
  .device-state { font-size: 0.85rem; font-weight: 500; margin-top: 4px; transition: color 0.3s; }
  .on  { color: #4fc3f7; }
  .off { color: #3a3a5c; }
  /* command hints */
  .hints {
    width: 100%; max-width: 320px;
    margin-top: 1.5rem;
    border: 1px solid #1e1e3a;
    border-radius: 12px;
    overflow: hidden;
  }
  .hints summary {
    padding: 10px 14px;
    font-size: 0.75rem;
    color: #505080;
    cursor: pointer;
    user-select: none;
  }
  .hints-body {
    padding: 0 14px 12px;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .hint-group h4 {
    font-size: 0.68rem;
    color: #404070;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-bottom: 4px;
  }
  .hint-group p {
    font-size: 0.72rem;
    color: #6060a0;
    line-height: 1.7;
  }
  .footer-hint { font-size: 0.72rem; color: #404060; margin-top: 1.5rem; text-align: center; line-height: 1.6; }
</style>
</head>
<body>
<div class="subtitle">English &amp; Mungaka</div>

<div class="lang-toggle">
  <button class="lang-btn active" id="btnEN" onclick="setLang('en-US')">English</button>
  <button class="lang-btn"        id="btnMU" onclick="setLang('fr-FR')">Mungaka</button>
</div>

<button class="mic-btn" id="micBtn" onclick="startListening()">
  <svg viewBox="0 0 24 24"><path d="M12 1a4 4 0 0 1 4 4v6a4 4 0 0 1-8 0V5a4 4 0 0 1 4-4zm-1.5 16.93A8 8 0 0 1 4 10H2a10 10 0 0 0 9 9.93V22h2v-2.07A10 10 0 0 0 22 10h-2a8 8 0 0 1-7.5 7.93z"/></svg>
</button>

<div class="status" id="status">Tap to speak</div>
<div class="heard"  id="heard"></div>

<div class="result-card" id="resultCard">
  <div class="command-label" id="commandLabel" style="color:#2a2a4a;">—</div>
  <div class="command-code"  id="commandCode"></div>
  <div class="confidence"    id="commandConf"></div>
</div>

<div class="devices">
  <div class="device" id="fanCard">
    <div class="device-icon">🌀</div>
    <div class="device-name">Fan</div>
    <div class="device-state off" id="fanState">OFF</div>
  </div>
  <div class="device" id="lightCard">
    <div class="device-icon">💡</div>
    <div class="device-name">Light</div>
    <div class="device-state off" id="lightState">OFF</div>
  </div>
</div>

<details class="hints">
  <summary>Command examples</summary>
  <div class="hints-body">
    <div class="hint-group">
      <h4>Fan</h4>
      <p>
        Turn on the fan<br>
        Fan on / Fan off<br>
        tɔ̀ fan náà<br>
        bɔ̀ fan náà<br>
        ŋgɛ́ fan
      </p>
    </div>
    <div class="hint-group">
      <h4>Light</h4>
      <p>
        Turn on the light<br>
        Light on / Light off<br>
        tɔ̀ nkɔ́m náà<br>
        bɔ̀ nkɔ́m náà<br>
        ŋgɛ́ nkɔ́m
      </p>
    </div>
  </div>
</details>

<div class="footer-hint">
  Uses your browser's speech recognition.<br>
  For Mungaka: tap <strong>Mungaka</strong> above for better recognition.
</div>

<script>
const btn        = document.getElementById('micBtn');
const status     = document.getElementById('status');
const heard      = document.getElementById('heard');
const cmdLabel   = document.getElementById('commandLabel');
const cmdCode    = document.getElementById('commandCode');
const cmdConf    = document.getElementById('commandConf');
const fanState   = document.getElementById('fanState');
const lightState = document.getElementById('lightState');
const fanCard    = document.getElementById('fanCard');
const lightCard  = document.getElementById('lightCard');

const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
if (!SpeechRecognition) {
  status.textContent = 'Speech API not supported — use Chrome or Edge';
}

// Language setting
// For Mungaka we use fr-FR as the closest STT language that handles
// some Mungaka phonemes (velar/labial stops, tonal vowels) better than en-US.
let currentLang = 'en-US';

function setLang(lang) {
  currentLang = lang;
  document.getElementById('btnEN').classList.toggle('active', lang === 'en-US');
  document.getElementById('btnMU').classList.toggle('active', lang === 'fr-FR');
}

function startListening() {
  if (!SpeechRecognition) return;

  const recog = new SpeechRecognition();
  recog.lang = currentLang;
  recog.interimResults = false;
  recog.maxAlternatives = 3;   // get top-3 alternatives for better coverage

  recog.onstart = () => {
    btn.classList.add('listening');
    status.textContent = 'Listening…';
    heard.textContent  = '';
  };

  recog.onresult = async (e) => {
    // Collect all alternatives and send them all; the server picks the best
    const alternatives = [];
    for (let i = 0; i < e.results[0].length; i++) {
      alternatives.push(e.results[0][i].transcript);
    }
    const primaryText = alternatives[0];
    heard.textContent  = '"' + primaryText + '"';
    status.textContent = 'Processing…';
    btn.classList.remove('listening');

    try {
      const res  = await fetch('/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ text: primaryText, alternatives })
      });
      const data = await res.json();
      showResult(data);
    } catch (err) {
      status.textContent = 'Server error — is Flask running?';
    }
  };

  recog.onerror = (e) => {
    btn.classList.remove('listening');
    status.textContent = 'Error: ' + e.error;
  };

  recog.onend = () => {
    btn.classList.remove('listening');
    if (status.textContent === 'Listening…') status.textContent = 'Tap to speak';
  };

  recog.start();
}

function showResult(data) {
  const classMap = {
    FAN_ON:'fan-on', FAN_OFF:'fan-off',
    LIGHT_ON:'light-on', LIGHT_OFF:'light-off', UNKNOWN:'unknown'
  };
  cmdLabel.className  = 'command-label ' + (classMap[data.command] || 'unknown');
  cmdLabel.textContent = data.command.replace('_', ' ');
  cmdCode.textContent  = data.code ? 'Code: ' + data.code : '';
  cmdConf.textContent  = 'Confidence: ' + (data.confidence * 100).toFixed(0) + '%';
  status.textContent   = data.command === 'UNKNOWN'
    ? 'Not recognised — try again'
    : '✓ Command received';

  if (data.command === 'FAN_ON') {
    fanState.textContent = 'ON'; fanState.className = 'device-state on';
    fanCard.classList.add('active');
  }
  if (data.command === 'FAN_OFF') {
    fanState.textContent = 'OFF'; fanState.className = 'device-state off';
    fanCard.classList.remove('active');
  }
  if (data.command === 'LIGHT_ON') {
    lightState.textContent = 'ON'; lightState.className = 'device-state on';
    lightCard.classList.add('active');
  }
  if (data.command === 'LIGHT_OFF') {
    lightState.textContent = 'OFF'; lightState.className = 'device-state off';
    lightCard.classList.remove('active');
  }
}
</script>
</body>
</html>"""

#  Routes ─
@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/predict', methods=['POST'])
def predict():
    body         = request.json or {}
    primary_text = body.get('text', '')
    alternatives = body.get('alternatives', [primary_text])

    # Try each alternative; pick the result with highest confidence
    best_label, best_conf, best_text = "UNKNOWN", 0.0, primary_text
    for alt in alternatives:
        if not alt:
            continue
        label, conf = predict_command(alt)
        if label != "UNKNOWN" and conf > best_conf:
            best_label, best_conf, best_text = label, conf, alt
        elif label == "UNKNOWN" and best_label == "UNKNOWN":
            best_conf = max(best_conf, conf)

    return jsonify({
        'text':       primary_text,
        'matched_on': best_text,
        'command':    best_label,
        'confidence': best_conf,
        'code':       COMMAND_MAP.get(best_label),
    })

#  Entry Point 
if __name__ == '__main__':
    print("Open on your phone:")
    import socket
    ip = socket.gethostbyname(socket.gethostname())
    print(f"  http://{ip}:5000\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
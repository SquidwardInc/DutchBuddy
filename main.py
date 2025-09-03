from __future__ import annotations
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, constr, conlist, validator
from typing import Dict, List, Optional, Literal
from datetime import datetime, timedelta
import math
import re

app = FastAPI(title="Dutch Buddy API", version="0.1")

# --- CORS (tighten origins in prod) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # set to your frontend origin(s)
    allow_credentials=True,
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)

# --- Types ---
Level = Literal["A1", "A2", "B1", "B2", "C1"]

class Scores(BaseModel):
    vocab: float = Field(ge=0.0, le=1.0)
    grammar: float = Field(ge=0.0, le=1.0)
    comprehension: float = Field(ge=0.0, le=1.0)
    fluency: float = Field(ge=0.0, le=1.0)

    def mean(self) -> float:
        return (self.vocab + self.grammar + self.comprehension + self.fluency) / 4.0

class Coach(BaseModel):
    proposed_level: Level
    scores: Scores
    target_lang_ratio_next: float = Field(ge=0.1, le=1.0)
    focus_next: conlist(str, min_items=0, max_items=5) = []
    feedback_keypoints: conlist(str, min_items=0, max_items=5) = []

class State(BaseModel):
    level: Level = "A1"
    overall: float = 0.30  # EMA baseline
    targetRatio: float = 0.30
    focus: List[str] = ["introductions"]
    last_prompt: Optional[str] = None
    updated_at: datetime = Field(default_factory=datetime.utcnow)

class ChatRequest(BaseModel):
    user_id: constr(strip_whitespace=True, min_length=1, max_length=128)
    message: constr(strip_whitespace=True, min_length=1, max_length=1000)

class ChatResponse(BaseModel):
    assistant_text: str
    coach: Coach
    state: State

# --- In-memory stores (replace with DB/redis in prod) ---
USER_STATE: Dict[str, State] = {}

# --- Simple token-bucket rate limiting per IP ---
RATE_LIMIT = {"capacity": 20, "refill_per_sec": 0.5}
BUCKETS: Dict[str, Dict[str, float]] = {}  # ip -> {"tokens": float, "ts": float}

def allow_request(ip: str) -> bool:
    now = datetime.utcnow().timestamp()
    b = BUCKETS.setdefault(ip, {"tokens": RATE_LIMIT["capacity"], "ts": now})
    elapsed = max(0.0, now - b["ts"])
    b["tokens"] = min(RATE_LIMIT["capacity"], b["tokens"] + elapsed * RATE_LIMIT["refill_per_sec"])
    b["ts"] = now
    if b["tokens"] >= 1.0:
        b["tokens"] -= 1.0
        return True
    return False

# --- Level mapping helpers ---
def level_from_overall(x: float) -> Level:
    if x <= 0.35: return "A1"
    if x <= 0.55: return "A2"
    if x <= 0.70: return "B1"
    if x <= 0.85: return "B2"
    return "C1"

def ema(prev: float, cur: float, alpha: float = 0.25) -> float:
    return prev * (1 - alpha) + cur * alpha

# --- Heuristic evaluator (fast, no external calls) ---
DUTCH_COMMON = set("""
ik jij je u hij zij ze het wij we jullie hun mijn jouw zijn haar ons jullie hun
ben bent is zijn was waren heb hebt heeft hebben had hadden wil wilt willen
gaan gaat gaan ging gingen kan kunt kunnen kon konden moet moeten mogen mag mogen
en maar want omdat dat als of niet geen wel al nog
""".split())

def estimate_dutch_ratio(text: str) -> float:
    # crude: percent of tokens that look Dutch (from small set + diacritics/character patterns)
    tokens = re.findall(r"[a-zA-ZÀ-ÿ]+", text.lower())
    if not tokens: return 0.0
    hits = sum(1 for t in tokens if t in DUTCH_COMMON or re.search(r"(ij|aa|ee|oo|uu|sch|cht)$", t))
    return hits / len(tokens)

def evaluate_reply(user_text: str, expected_topic: Optional[str], level: Level) -> Scores:
    text = user_text.strip()
    dutch_ratio = estimate_dutch_ratio(text)
    length = len(text.split())
    # comprehension: did they address the topic? (very rough keyword presence)
    comp = 0.6
    if expected_topic:
        topic_hit = any(w in text.lower() for w in re.findall(r"[a-zA-Z]+", expected_topic.lower()))
        comp = 0.85 if topic_hit else 0.5
    # grammar proxy: punctuation + basic verb presence + simple word-order cues
    verb_hit = bool(re.search(r"\b(ben|is|zijn|heb|heeft|hebben|ga|gaat|gaan|doe|doet|doen)\b", text.lower()))
    grammar = 0.7 if verb_hit else 0.45
    # vocab proxy: dutch_ratio + length
    vocab = min(0.95, 0.4 + 0.4 * dutch_ratio + 0.01 * min(length, 30))
    # fluency proxy: sentence continuity, fewer ellipses/excess commas
    disfluencies = len(re.findall(r"\.\.\.|,,|--", text))
    flu = max(0.35, min(0.9, 0.5 + 0.3 * dutch_ratio - 0.1 * disfluencies + 0.01 * min(length, 40)))
    return Scores(vocab=vocab, grammar=grammar, comprehension=comp, fluency=flu)

# --- Response generator ---
def plan_next_ratio(current_ratio: float, mean_score: float) -> float:
    # nudge up/down with damping
    target = current_ratio + (0.15 if mean_score >= 0.65 else (-0.10 if mean_score < 0.45 else 0.0))
    return max(0.10, min(1.0, round(target, 2)))

def choose_focus(level: Level, last_focus: List[str]) -> List[str]:
    table = {
        "A1": ["introductions", "present_simple", "ik_hou_van"],
        "A2": ["time_expressions", "present_perfect", "separable_verbs"],
        "B1": ["omdat_want", "word_order_subclause", "advice_modals"],
        "B2": ["relative_clauses", "passive_voice", "idioms"],
        "C1": ["register_shift", "hedging", "nuance_markers"],
    }
    focus = table[level][:2]
    # keep at most 3, include one prior if helpful
    if last_focus:
        for f in last_focus:
            if f not in focus and len(focus) < 3:
                focus.append(f)
    return focus

def craft_assistant_text(level: Level, ratio: float, focus: List[str]) -> str:
    # Keep messages short; mix Dutch/English according to ratio
    eng_scaffold = {
        "A1": "Let’s talk about hobbies. Use: “Ik hou van … / Mijn hobby is …”.",
        "A2": "Tell me about your weekend. Use perfect tense: “Ik heb … gedaan.”",
        "B1": "Give a preference and a reason using ‘want/omdat’.",
        "B2": "Explain a process using relative clauses.",
        "C1": "Argue a nuanced opinion and hedge your claims.",
    }[level]

    dutch_core = {
        "A1": "Vraag: Wat zijn je hobby’s? Probeer: “Ik hou van ___.”",
        "A2": "Vraag: Hoe was je weekend? Zeg: “Ik heb ___ gedaan.”",
        "B1": "Vraag: Wat vind je beter en waarom? Gebruik ‘omdat’ of ‘want’.",
        "B2": "Opdracht: Leg uit hoe je koffie maakt, met een bijzin die begint met ‘die/dat’.",
        "C1": "Opdracht: Bespreek de voor- en nadelen, met nuance en hedging.",
    }[level]

    # simple mixing
    dutch_len = round(ratio * 100)
    if dutch_len <= 30:
        return f"{eng_scaffold}\nIn het Nederlands (easy): {dutch_core}"
    elif dutch_len <= 70:
        return f"{dutch_core}\nTip: {eng_scaffold}"
    else:
        return f"{dutch_core}\nMini-drill: Vul in → “Ik ____ van muziek luisteren.” / “Ik heb ____ gedaan.”"

def sanitized_preview(text: str, limit: int = 120) -> str:
    # safe for logs; no HTML rendering anywhere
    t = text.replace("\n", " ").replace("\r", " ")
    return (t[:limit] + "…") if len(t) > limit else t

# --- Routes ---
@app.get("/health")
def health():
    return {"ok": True, "ts": datetime.utcnow().isoformat()}

@app.get("/state/{user_id}", response_model=State)
def get_state(user_id: str):
    return USER_STATE.setdefault(user_id, State())

@app.post("/reset/{user_id}")
def reset(user_id: str):
    USER_STATE[user_id] = State()
    return {"ok": True}

@app.post("/chat", response_model=ChatResponse)
async def chat(req: Request, body: ChatRequest):
    ip = req.client.host if req.client else "unknown"
    if not allow_request(ip):
        raise HTTPException(status_code=429, detail="Too many requests, please slow down.")

    # Get user state
    s = USER_STATE.setdefault(body.user_id, State())

    # --- Evaluate learner reply (no HTML; no raw logs) ---
    user_text = body.message
    scores = evaluate_reply(user_text, expected_topic=s.last_prompt, level=s.level)
    avg = scores.mean()
    new_overall = ema(s.overall, avg)
    new_level = level_from_overall(new_overall)
    next_ratio = plan_next_ratio(s.targetRatio, avg)
    next_focus = choose_focus(new_level, s.focus)

    coach = Coach(
        proposed_level=new_level,
        scores=scores,
        target_lang_ratio_next=next_ratio,
        focus_next=next_focus,
        feedback_keypoints=[
            "Keep answers on-topic.",
            "Use a main verb in simple clauses.",
            "Try short Dutch chunks even if unsure."
        ][:3]
    )

    # --- Generate assistant message for next turn ---
    assistant_text = craft_assistant_text(new_level, next_ratio, next_focus)

    # --- Update state ---
    s.level = new_level
    s.overall = float(round(new_overall, 4))
    s.targetRatio = next_ratio
    s.focus = next_focus
    s.last_prompt = assistant_text  # next expected topic reference
    s.updated_at = datetime.utcnow()
    USER_STATE[body.user_id] = s

    # Minimal, safe server-side logging (truncate & escape newlines)
    print(f"[chat] ip={ip} user={body.user_id!r} msg={sanitized_preview(user_text)!r} lvl={new_level} avg={avg:.2f} ratio->{next_ratio}")

    return ChatResponse(assistant_text=assistant_text, coach=coach, state=s)


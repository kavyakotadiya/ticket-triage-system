#!/usr/bin/env python3
"""Premium two-page Streamlit interface for the Ticket Triage System."""

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import ID_TO_CATEGORY, ID_TO_PRIORITY, PRIORITIES, TicketTriageModel
from src.tokenizer import CustomTokenizer

st.set_page_config(
    page_title="Ticket Triage System",
    page_icon="T",
    layout="wide",
    initial_sidebar_state="collapsed",
)

VOCAB_JSON = str(PROJECT_ROOT / "data" / "vocab.json")
CHECKPOINT = str(PROJECT_ROOT / "checkpoints" / "best_model.pt")
DEMO_CSV = PROJECT_ROOT / "ticket_triage_live_demo.csv"
MAX_SEQ_LEN = 100
BATCH_SIZE = 32

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Manrope:wght@600;700;800&display=swap');

:root {
  --navy:#071426; --navy2:#0b1e35; --blue:#398bff; --cyan:#36d6e8;
  --teal:#18b6a4; --text:#f4f8ff; --muted:#a8b9cc;
  --line:rgba(125,180,255,.18); --green:#66d6a2; --amber:#e8bb70; --red:#ef817b;
}

html,body,[data-testid="stAppViewContainer"],.stApp {
  background:#071426 !important; color:var(--text); font-family:"Inter",sans-serif;
}

html, body {
  min-height:100%;
  height:auto !important;
  overflow-x:hidden;
}

[data-testid="stAppViewContainer"] {
  position:relative !important;
  height:auto !important;
  min-height:100vh !important;
  overflow-x:hidden !important;
  overflow-y:visible !important;
}

.stApp {
  position:relative !important;
  min-height:100vh !important;
  height:auto !important;
  overflow-x:hidden !important;
  overflow-y:visible !important;
  background:
    radial-gradient(ellipse 52% 42% at 76% 10%,rgba(57,139,255,.19),transparent 70%),
    radial-gradient(ellipse 38% 34% at 8% 72%,rgba(54,214,232,.10),transparent 74%),
    radial-gradient(ellipse 30% 26% at 86% 82%,rgba(24,182,164,.08),transparent 72%),
    linear-gradient(145deg,#071426 0%,#0a1b31 48%,#071426 100%) !important;
}

.stApp::before,.stApp::after {
  content:"";position:fixed;inset:-12%;pointer-events:none;z-index:0;
}
.stApp::before {
  opacity:.52;
  background-image:
    radial-gradient(circle,rgba(205,232,255,.58) 0 1px,transparent 1.7px),
    radial-gradient(circle,rgba(54,214,232,.38) 0 1px,transparent 1.7px),
    radial-gradient(circle,rgba(255,255,255,.42) 0 1px,transparent 1.7px);
  background-size:180px 180px,310px 310px,430px 430px;
  background-position:20px 30px,100px 160px,180px 70px;
  animation:starFloat 52s linear infinite;
}
.stApp::after {
  opacity:.18;
  background:
    radial-gradient(ellipse at 22% 24%,rgba(57,139,255,.28),transparent 18%),
    radial-gradient(ellipse at 78% 68%,rgba(54,214,232,.18),transparent 16%);
  filter:blur(24px);animation:meshMove 17s ease-in-out infinite alternate;
}
@keyframes starFloat { to { transform:translate3d(-70px,90px,0); } }
@keyframes meshMove { to { transform:translate3d(2.5%,1.5%,0) scale(1.05); } }
@keyframes revealUp { from{opacity:0;transform:translateY(22px);filter:blur(7px)} to{opacity:1;transform:none;filter:blur(0)} }
@keyframes revealLine { from{opacity:0;transform:translateX(-18px)} to{opacity:1;transform:none} }
@keyframes barReveal { from{width:0} }
@keyframes orbPulse { 50%{transform:scale(1.06);opacity:.72} }
@keyframes sweep { from{transform:translateX(-120%)} to{transform:translateX(120%)} }

[data-testid="stHeader"],[data-testid="stToolbar"],#MainMenu,footer{display:none}
[data-testid="stSidebar"]{display:none}
.block-container{
  position:relative;z-index:2;max-width:1320px!important;
  padding:0 2rem 4rem!important;
}

.global-nav{
  position:sticky;top:0;z-index:20;height:78px;
  display:flex;align-items:center;justify-content:space-between;
  margin:0 -2rem;padding:0 2rem;
  background:rgba(7,20,38,.72);backdrop-filter:blur(16px);
  border-bottom:1px solid rgba(125,180,255,.11);
}
.brand{font-family:"Manrope","Inter",sans-serif;font-size:.9rem;font-weight:800;letter-spacing:.08em}
.brand-dot{width:7px;height:7px;border-radius:50%;display:inline-block;margin-right:.55rem;background:var(--cyan);box-shadow:0 0 16px rgba(54,214,232,.8)}

[data-testid="stPills"] [role="radiogroup"]{
  border:1px solid var(--line);border-radius:999px;padding:.28rem;
  background:rgba(255,255,255,.025);
}
[data-testid="stPills"] [role="radio"]{
  border:1px solid transparent;border-radius:999px;color:#9fb0c5;
  padding:.48rem .82rem;transition:.22s ease;
}
[data-testid="stPills"] [role="radio"][aria-checked="true"]{
  color:#f7fbff;border-color:rgba(54,214,232,.24);
  background:rgba(54,214,232,.09);
  box-shadow:0 0 20px rgba(54,214,232,.08);
}

.hero{
  min-height:610px;display:grid;grid-template-columns:1.08fr .92fr;
  align-items:center;gap:2.2rem;
  padding:4.5rem 0 3.5rem;
  position:relative;
}
.hero-eyebrow{color:#8dd6e8;font-size:.72rem;text-transform:uppercase;letter-spacing:.23em;margin-bottom:1.35rem;animation:revealLine .75s .12s both}
.hero h1{
  font-family:"Manrope","Inter",sans-serif;
  font-size:clamp(3.7rem,7vw,7.2rem);line-height:.91;
  letter-spacing:-.075em;margin:0;max-width:760px;
  text-wrap:balance;animation:revealUp 1s .25s cubic-bezier(.2,.7,.2,1) both;
  text-shadow:0 0 42px rgba(57,139,255,.12);
}
.hero-support{
  font-family:"Manrope","Inter",sans-serif;font-size:clamp(1.15rem,2vw,1.65rem);
  color:#dfeeff;line-height:1.35;margin:1.35rem 0 .8rem;animation:revealUp .85s .42s both;
}
.hero-description{max-width:650px;color:var(--muted);line-height:1.75;font-size:1.02rem;animation:revealUp .85s .58s both}
.hero-actions{display:flex;gap:.75rem;margin-top:1.7rem;animation:revealUp .85s .72s both}

.orb-stage{height:430px;position:relative;display:flex;align-items:center;justify-content:center;perspective:900px}
.orb{
  width:330px;height:330px;border-radius:50%;position:absolute;
  background:
    radial-gradient(circle at 38% 30%,rgba(207,244,255,.34),transparent 8%),
    radial-gradient(circle at 50% 55%,rgba(57,139,255,.20),rgba(54,214,232,.10) 38%,transparent 68%);
  border:1px solid rgba(142,205,255,.16);
  box-shadow:0 0 70px rgba(57,139,255,.13),inset 0 0 65px rgba(54,214,232,.07);
  animation:orbPulse 6s ease-in-out infinite;
}
.orb::before,.orb::after{
  content:"";position:absolute;inset:12%;border:1px solid rgba(139,202,255,.16);border-radius:50%;
  transform:rotateX(68deg) rotateZ(28deg);
}
.orb::after{inset:28%;transform:rotateY(64deg) rotateZ(-20deg)}
.node{
  position:absolute;width:8px;height:8px;border-radius:50%;
  background:#83dcf1;box-shadow:0 0 18px rgba(54,214,232,.9);
  animation:orbPulse 3.8s ease-in-out infinite;
}
.n1{left:18%;top:28%}.n2{right:16%;top:36%;animation-delay:-1s}.n3{left:31%;bottom:15%;animation-delay:-2s}.n4{right:28%;bottom:20%;animation-delay:-.5s}
.orb-line{
  position:absolute;height:1px;width:260px;background:linear-gradient(90deg,transparent,rgba(95,178,255,.28),transparent);
  transform:rotate(-18deg);overflow:hidden;
}
.orb-line::after{content:"";position:absolute;width:40%;height:100%;background:linear-gradient(90deg,transparent,#b9efff,transparent);animation:sweep 4s linear infinite}

.page-section{padding:5.2rem 0;border-top:1px solid rgba(125,180,255,.10)}
.section-heading{
  font-family:"Manrope","Inter",sans-serif;font-size:clamp(2rem,4vw,3.8rem);
  line-height:1.05;letter-spacing:-.055em;max-width:760px;margin:.15rem 0 1rem;
}
.section-intro{color:var(--muted);max-width:660px;line-height:1.75;margin-bottom:2rem}

.problem-grid,.solution-grid,.capability-grid,.tech-grid{display:grid;gap:.85rem}
.problem-grid{grid-template-columns:repeat(3,minmax(0,1fr))}
.solution-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
.capability-grid{grid-template-columns:repeat(3,minmax(0,1fr))}
.tech-grid{grid-template-columns:repeat(6,minmax(0,1fr))}

.glass-card{
  border:1px solid var(--line);border-radius:18px;
  background:linear-gradient(145deg,rgba(255,255,255,.055),rgba(255,255,255,.018));
  padding:1.35rem;min-height:155px;
  transition:.28s ease;
}
.glass-card:hover{transform:translateY(-4px);border-color:rgba(54,214,232,.28);box-shadow:0 18px 44px rgba(0,0,0,.22)}
.card-index{color:#71d6e7;font-size:.68rem;letter-spacing:.16em;text-transform:uppercase}
.card-title{font-family:"Manrope","Inter",sans-serif;font-size:1.12rem;margin:.7rem 0 .45rem}
.card-copy{color:var(--muted);line-height:1.65;font-size:.88rem}

.process-grid{
  display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.8rem;
  position:relative;
}
.process-grid::before{
  content:"";position:absolute;left:8%;right:8%;top:47px;height:1px;
  background:linear-gradient(90deg,transparent,rgba(54,214,232,.4),rgba(57,139,255,.32),transparent);
}
.process-step{position:relative;text-align:center;padding:.25rem}
.step-node{
  width:94px;height:94px;border-radius:50%;margin:0 auto 1rem;
  display:flex;align-items:center;justify-content:center;
  border:1px solid rgba(54,214,232,.25);
  background:radial-gradient(circle,rgba(57,139,255,.18),rgba(7,20,38,.78) 68%);
  box-shadow:0 0 32px rgba(54,214,232,.08);
  font-family:"Manrope","Inter",sans-serif;font-size:1.35rem;
}
.step-title{font-weight:700;margin-bottom:.35rem}
.step-copy{color:var(--muted);font-size:.82rem;line-height:1.55;padding:0 .4rem}

.tech-card{text-align:center;min-height:112px;padding:1.1rem .6rem}
.tech-mark{font-family:"Manrope","Inter",sans-serif;font-size:1.12rem;color:#dbeeff;margin-bottom:.35rem}
.tech-name{color:var(--muted);font-size:.74rem}

.final-cta{
  margin-top:5rem;padding:4.5rem 2rem;text-align:center;
  border:1px solid var(--line);border-radius:24px;
  background:radial-gradient(circle at 50% 0%,rgba(57,139,255,.14),transparent 48%),rgba(255,255,255,.018);
  overflow:hidden;
}
.final-cta h2{font-family:"Manrope","Inter",sans-serif;font-size:clamp(2.2rem,5vw,4.6rem);letter-spacing:-.06em;margin:0 0 .8rem}
.final-cta p{color:var(--muted);margin:0 auto 1.5rem;max-width:620px}

.stButton>button,.stDownloadButton>button{
  min-height:44px;border-radius:11px!important;font-weight:700!important;
  transition:.22s cubic-bezier(.2,.7,.2,1)!important;
}
.stButton>button[kind="primary"]{
  border:1px solid rgba(54,214,232,.34)!important;
  background:linear-gradient(135deg,#bceaf0,#76c8e8)!important;
  color:#071426!important;box-shadow:0 12px 34px rgba(54,214,232,.12)!important;
}
.stButton>button[kind="secondary"],.stDownloadButton>button{
  border:1px solid var(--line)!important;background:rgba(255,255,255,.035)!important;color:#dcecff!important;
}
.stButton>button:hover,.stDownloadButton>button:hover{
  transform:translateY(-2px);border-color:rgba(54,214,232,.5)!important;
  box-shadow:0 14px 32px rgba(57,139,255,.12)!important;
}
.stButton>button:active,.stDownloadButton>button:active{transform:translateY(0) scale(.985)!important}

.workspace-heading{padding:3.4rem 0 1.5rem}
.workspace-heading h1{font-family:"Manrope","Inter",sans-serif;font-size:clamp(2.4rem,5vw,4.8rem);letter-spacing:-.065em;margin:.15rem 0 .55rem}
.workspace-heading p{color:var(--muted);margin:0}
.status-strip{display:flex;gap:.65rem;margin-top:1.15rem}
.status-pill{border:1px solid var(--line);border-radius:999px;padding:.48rem .72rem;color:#b5c8db;font-size:.72rem;background:rgba(255,255,255,.018)}
.status-dot{width:6px;height:6px;border-radius:50%;display:inline-block;margin-right:.42rem;background:var(--teal);box-shadow:0 0 12px rgba(24,182,164,.8)}

.workspace-section{margin:1.2rem 0 4.5rem}
.workspace-section h2{font-family:"Manrope","Inter",sans-serif;font-size:clamp(1.5rem,2.5vw,2.35rem);letter-spacing:-.04em;margin:.15rem 0 .65rem}
.workspace-subtitle{color:var(--muted);font-size:.88rem;margin-bottom:1.25rem}
.input-surface,.result-surface,.batch-surface{
  border:1px solid var(--line);border-radius:18px;
  background:linear-gradient(145deg,rgba(255,255,255,.045),rgba(255,255,255,.014));
  padding:1.25rem;transition:.25s ease;
}
.surface-label{color:#91abc4;font-size:.65rem;text-transform:uppercase;letter-spacing:.16em;margin-bottom:.85rem}

.stTextInput label,.stTextArea label,.stSelectbox label,.stFileUploader label{
  color:#dfeeff!important;font-size:.82rem!important;font-weight:600!important;
}
.stTextInput>div>div>input,.stTextArea textarea,.stSelectbox>div>div{
  background:rgba(3,10,20,.72)!important;border:1px solid var(--line)!important;
  border-radius:11px!important;color:var(--text)!important;transition:.2s ease!important;
}
.stTextInput>div>div>input:focus,.stTextArea textarea:focus,.stSelectbox>div>div:focus-within{
  border-color:rgba(54,214,232,.48)!important;box-shadow:0 0 0 3px rgba(54,214,232,.055)!important;
}
.stTextInput>div>div>input::placeholder,.stTextArea textarea::placeholder{color:#6d7d8d!important}
.stFileUploader>div{
  background:rgba(3,10,20,.46)!important;border:1px dashed rgba(125,180,255,.24)!important;
  border-radius:16px!important;min-height:150px;
}

.prediction-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.8rem}
.prediction-panel{border:1px solid var(--line);border-radius:16px;padding:1.05rem;background:rgba(255,255,255,.018)}
.prediction-name{color:#91abc4;font-size:.65rem;text-transform:uppercase;letter-spacing:.14em;margin-bottom:.7rem}
.prediction-value{font-family:"Manrope","Inter",sans-serif;font-size:clamp(1.05rem,1.5vw,1.4rem);font-weight:700;line-height:1.25}
.priority-low{color:var(--green)}.priority-medium{color:var(--amber)}.priority-high{color:var(--red)}
.confidence-block{margin-top:1.15rem}
.confidence-track{height:4px;border-radius:99px;background:rgba(255,255,255,.07);overflow:hidden}
.confidence-fill{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--blue),var(--cyan));animation:barReveal .9s cubic-bezier(.2,.7,.2,1) both}
.confidence-copy{display:flex;justify-content:space-between;color:#aebed0;font-size:.75rem;margin:.38rem 0 .42rem}
.empty-output{min-height:315px;display:flex;align-items:center;justify-content:center;text-align:center;color:#7f94a8;border:1px solid var(--line);border-radius:16px}

.summary-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem;margin:1.15rem 0}
.summary-item{border-left:1px solid var(--line);padding:.2rem 0 .2rem 1rem}
.summary-label{color:#91a5ba;font-size:.64rem;text-transform:uppercase;letter-spacing:.12em}
.summary-value{font-family:"Manrope","Inter",sans-serif;font-size:1.18rem;margin-top:.28rem}
.chart-heading{color:#a7bacd;font-size:.68rem;text-transform:uppercase;letter-spacing:.12em;margin:.25rem 0 .6rem}
.stDataFrame{border:1px solid var(--line);border-radius:14px;overflow:hidden}

@media(hover:hover) and (pointer:fine){
  html,body,[data-testid="stAppViewContainer"],.stApp,button,input,textarea,[role="button"],a{
    cursor:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='34' height='34' viewBox='0 0 34 34'%3E%3Ccircle cx='17' cy='17' r='11' fill='rgba(54,214,232,.04)' stroke='%2336d6e8' stroke-opacity='.7' stroke-width='1'/%3E%3Ccircle cx='17' cy='17' r='2' fill='%23dffaff'/%3E%3C/svg%3E") 17 17,auto!important;
  }
}

@media(max-width:900px){
  .block-container{padding:0 .75rem 3rem!important}.global-nav{margin:0 -.75rem;padding:0 .75rem}
  .hero{grid-template-columns:1fr;min-height:auto;padding:3.5rem 0}.orb-stage{height:300px}.orb{width:260px;height:260px}
  .problem-grid,.solution-grid,.capability-grid,.process-grid{grid-template-columns:1fr}
  .process-grid::before{display:none}.tech-grid{grid-template-columns:repeat(3,minmax(0,1fr))}
  .prediction-grid,.summary-grid{grid-template-columns:1fr}
}

@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}
  .stApp::before,.stApp::after{animation:none}
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the trained Transformer...")
def load_model_and_tokenizer():
    if not os.path.exists(VOCAB_JSON):
        raise FileNotFoundError(f"Vocabulary file not found: {VOCAB_JSON}")
    tokenizer = CustomTokenizer(max_vocab_size=10000, max_length=MAX_SEQ_LEN)
    tokenizer.load_vocab(VOCAB_JSON)
    if not os.path.exists(CHECKPOINT):
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    device = torch.device("cpu")
    checkpoint = torch.load(CHECKPOINT, map_location=device)
    cfg = checkpoint["config"]
    model = TicketTriageModel(
        vocab_size=cfg["vocab_size"], d_model=cfg["d_model"],
        num_heads=cfg["num_heads"], num_layers=cfg["num_layers"],
        ff_dim=cfg["ff_dim"], max_seq_len=cfg["max_seq_len"],
        num_categories=cfg["num_categories"],
        num_priorities=cfg["num_priorities"],
        dropout=cfg["dropout"], pad_id=cfg["pad_id"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return tokenizer, model, device


def predict_single(text, tokenizer, model, device):
    ids = tokenizer.pad_or_truncate(tokenizer.encode(text), MAX_SEQ_LEN)
    inp = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(inp)
    category_probs = F.softmax(output["category_logits"], dim=-1).squeeze(0).tolist()
    priority_probs = F.softmax(output["priority_logits"], dim=-1).squeeze(0).tolist()
    category_id = output["category_logits"].argmax(dim=-1).item()
    priority_id = output["priority_logits"].argmax(dim=-1).item()
    return {
        "category": ID_TO_CATEGORY[category_id],
        "priority": ID_TO_PRIORITY[priority_id],
        "category_confidence": category_probs[category_id],
        "priority_confidence": priority_probs[priority_id],
    }


def predict_batch(texts, tokenizer, model, device, progress=None):
    encoded = [
        tokenizer.pad_or_truncate(tokenizer.encode(str(text) if text else ""), MAX_SEQ_LEN)
        for text in texts
    ]
    results = []
    batch_count = (len(texts) + BATCH_SIZE - 1) // BATCH_SIZE
    with torch.no_grad():
        for index in range(batch_count):
            start = index * BATCH_SIZE
            end = min(start + BATCH_SIZE, len(texts))
            batch = torch.tensor(encoded[start:end], dtype=torch.long).to(device)
            output = model(batch)
            category_probs = F.softmax(output["category_logits"], dim=-1)
            priority_probs = F.softmax(output["priority_logits"], dim=-1)
            category_ids = output["category_logits"].argmax(dim=-1).tolist()
            priority_ids = output["priority_logits"].argmax(dim=-1).tolist()
            for row_index in range(end - start):
                category_id = category_ids[row_index]
                priority_id = priority_ids[row_index]
                results.append({
                    "predicted_category": ID_TO_CATEGORY[category_id],
                    "category_confidence": round(category_probs[row_index][category_id].item() * 100, 2),
                    "predicted_priority": ID_TO_PRIORITY[priority_id],
                    "priority_confidence": round(priority_probs[row_index][priority_id].item() * 100, 2),
                })
            if progress is not None:
                progress.progress(end / len(texts), text=f"Processing {end:,} / {len(texts):,} tickets...")
    return results


def read_file(uploaded):
    try:
        name = uploaded.name.lower()
        if name.endswith(".csv"):
            frame = pd.read_csv(uploaded)
        elif name.endswith(".xlsx"):
            frame = pd.read_excel(uploaded, engine="openpyxl")
        elif name.endswith(".xls"):
            frame = pd.read_excel(uploaded, engine="xlrd")
        else:
            return None, "Unsupported file type."
    except Exception as exc:
        return None, f"Could not read the file: {exc}"
    if frame.empty:
        return None, "The uploaded file is empty."
    return frame, None


def render_overview():
    st.markdown(
        """
        <section class="hero">
          <div>
            <div class="hero-eyebrow">AI / MACHINE LEARNING PROJECT</div>
            <h1>Intelligent Ticket Triage System</h1>
            <div class="hero-support">Transform Customer Support Into Structured Decisions.</div>
            <div class="hero-description">A custom Transformer-based multi-task classification system that automatically analyzes customer-support tickets and predicts their category and priority.</div>
            <div class="hero-actions"></div>
          </div>
          <div class="orb-stage" aria-hidden="true">
            <div class="orb"></div><span class="node n1"></span><span class="node n2"></span>
            <span class="node n3"></span><span class="node n4"></span>
            <div class="orb-line"></div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1, 1])
    with c1:
        if st.button("Explore the Project", use_container_width=True):
            st.session_state["overview_explore"] = True
    with c2:
        if st.button("Start Ticket Analysis", type="primary", use_container_width=True):
            st.session_state["page"] = "Analyze Tickets"
            st.rerun()

    st.markdown(
        """
        <section class="page-section">
          <div class="card-index">01 / THE CHALLENGE</div>
          <h2 class="section-heading">The Challenge of Manual Ticket Management</h2>
          <p class="section-intro">Customer-support teams receive many requests every day. Each ticket must be read and categorized manually, and its urgency must be determined. This can consume time and result in inconsistent classification.</p>
          <div class="problem-grid">
            <div class="glass-card"><div class="card-index">01</div><div class="card-title">Manual Classification</div><div class="card-copy">Every request requires a person to determine what it concerns.</div></div>
            <div class="glass-card"><div class="card-index">02</div><div class="card-title">Time-Consuming Processing</div><div class="card-copy">Repeated reading and sorting can slow down support workflows.</div></div>
            <div class="glass-card"><div class="card-index">03</div><div class="card-title">Inconsistent Prioritization</div><div class="card-copy">Different reviewers may judge the urgency of similar tickets differently.</div></div>
          </div>
        </section>

        <section class="page-section">
          <div class="card-index">02 / OUR SOLUTION</div>
          <h2 class="section-heading">An Intelligent Approach to Ticket Classification</h2>
          <p class="section-intro">Our system uses a custom Transformer encoder to analyze customer-support ticket text and generate two predictions: ticket category and ticket priority.</p>
          <div class="solution-grid">
            <div class="glass-card"><div class="card-index">CATEGORY PREDICTION</div><div class="card-title">Identify the type of issue</div><div class="card-copy">The model assigns the ticket to one of ten support categories.</div></div>
            <div class="glass-card"><div class="card-index">PRIORITY PREDICTION</div><div class="card-title">Identify urgency</div><div class="card-copy">The model assigns Low, Medium or High priority.</div></div>
          </div>
        </section>

        <section class="page-section">
          <div class="card-index">03 / HOW IT WORKS</div>
          <h2 class="section-heading">From Ticket Text to Classification</h2>
          <div class="process-grid">
            <div class="process-step"><div class="step-node">01</div><div class="step-title">Input</div><div class="step-copy">The user enters a ticket subject and description.</div></div>
            <div class="process-step"><div class="step-node">02</div><div class="step-title">Tokenization</div><div class="step-copy">The custom tokenizer converts text into numerical token IDs.</div></div>
            <div class="process-step"><div class="step-node">03</div><div class="step-title">Transformer Processing</div><div class="step-copy">The encoder processes text and contextual relationships.</div></div>
            <div class="process-step"><div class="step-node">04</div><div class="step-title">Predictions</div><div class="step-copy">Two heads predict category and priority.</div></div>
          </div>
        </section>

        <section class="page-section">
          <div class="card-index">04 / TECHNOLOGY</div>
          <h2 class="section-heading">Built With Machine Learning Technology</h2>
          <div class="tech-grid">
            <div class="glass-card tech-card"><div class="tech-mark">Py</div><div class="tech-name">Python</div></div>
            <div class="glass-card tech-card"><div class="tech-mark">PT</div><div class="tech-name">PyTorch</div></div>
            <div class="glass-card tech-card"><div class="tech-mark">PD</div><div class="tech-name">Pandas</div></div>
            <div class="glass-card tech-card"><div class="tech-mark">NP</div><div class="tech-name">NumPy</div></div>
            <div class="glass-card tech-card"><div class="tech-mark">SK</div><div class="tech-name">Scikit-learn</div></div>
            <div class="glass-card tech-card"><div class="tech-mark">ST</div><div class="tech-name">Streamlit</div></div>
          </div>
        </section>

        <section class="page-section">
          <div class="card-index">05 / CAPABILITIES</div>
          <h2 class="section-heading">Project Capabilities</h2>
          <div class="capability-grid">
            <div class="glass-card"><div class="card-title">Single Ticket Prediction</div><div class="card-copy">Analyze one support request.</div></div>
            <div class="glass-card"><div class="card-title">Batch Ticket Analysis</div><div class="card-copy">Process many tickets at once.</div></div>
            <div class="glass-card"><div class="card-title">Category Classification</div><div class="card-copy">Predict the type of support issue.</div></div>
            <div class="glass-card"><div class="card-title">Priority Classification</div><div class="card-copy">Predict Low, Medium or High priority.</div></div>
            <div class="glass-card"><div class="card-title">Confidence Scores</div><div class="card-copy">See model confidence for each prediction.</div></div>
            <div class="glass-card"><div class="card-title">Downloadable Results</div><div class="card-copy">Export batch predictions as CSV.</div></div>
          </div>
        </section>

        <section class="final-cta">
          <h2>Ready to Analyze Support Tickets?</h2>
          <p>Explore the working Ticket Triage System and see how customer-support requests are classified.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Launch Ticket Analysis", type="primary", use_container_width=True):
        st.session_state["page"] = "Analyze Tickets"
        st.rerun()


def render_analysis(tokenizer, model, device):
    def load_demonstration():
        st.session_state["single_subject"] = "Unable to log in to my account"
        st.session_state["single_description"] = (
            "I entered the correct credentials, but the application keeps showing "
            "an invalid credentials message."
        )

    def clear_single_ticket():
        st.session_state["single_subject"] = ""
        st.session_state["single_description"] = ""
        st.session_state.pop("single_result", None)

    def load_demonstration_batch():
        st.session_state["demo_batch_frame"] = pd.read_csv(DEMO_CSV)
        st.session_state["demo_batch_name"] = DEMO_CSV.name

    st.markdown(
        """
        <section class="workspace-heading">
          <div class="card-index">TICKET ANALYSIS WORKSPACE</div>
          <h1>Classify Support Tickets</h1>
          <p>Classify customer-support requests using our trained Transformer model.</p>
          <div class="status-strip">
            <div class="status-pill"><span class="status-dot"></span>Model loaded</div>
            <div class="status-pill"><span class="status-dot"></span>CPU inference</div>
            <div class="status-pill"><span class="status-dot"></span>Category + Priority</div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<section class="workspace-section">', unsafe_allow_html=True)
    st.markdown('<h2>Single Ticket Prediction</h2>', unsafe_allow_html=True)
    st.markdown('<div class="workspace-subtitle">Enter one ticket and generate category and priority predictions.</div>', unsafe_allow_html=True)
    left, right = st.columns([1.08, .92], gap="large")

    with left:
        st.markdown('<div class="input-surface"><div class="surface-label">Ticket input</div>', unsafe_allow_html=True)
        subject = st.text_input("Subject", key="single_subject", placeholder="e.g. Unable to access my account")
        description = st.text_area("Description", key="single_description", height=185, placeholder="Describe the customer's issue...")
        action_left, action_right = st.columns(2)
        with action_left:
            st.button(
                "Load demonstration ticket",
                use_container_width=True,
                on_click=load_demonstration,
            )
        with action_right:
            st.button(
                "Clear",
                use_container_width=True,
                on_click=clear_single_ticket,
            )
        predict_clicked = st.button("Predict Ticket", type="primary", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    if predict_clicked:
        text = f"{subject.strip()} {description.strip()}".strip()
        if not text:
            st.warning("Enter a subject or description before predicting.")
        else:
            try:
                with st.spinner("Analyzing ticket..."):
                    st.session_state["single_result"] = predict_single(text, tokenizer, model, device)
            except Exception as exc:
                st.error(f"Prediction error: {exc}")

    with right:
        st.markdown('<div class="result-surface"><div class="surface-label">Prediction</div>', unsafe_allow_html=True)
        result = st.session_state.get("single_result")
        if result:
            priority = str(result["priority"]).lower()
            st.markdown(
                f"""
                <div class="prediction-grid">
                  <div class="prediction-panel"><div class="prediction-name">Predicted category</div><div class="prediction-value">{result['category']}</div></div>
                  <div class="prediction-panel"><div class="prediction-name">Predicted priority</div><div class="prediction-value priority-{priority}">{priority.upper()}</div></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            category_confidence = result["category_confidence"] * 100
            priority_confidence = result["priority_confidence"] * 100
            st.markdown(
                f"""
                <div class="confidence-block">
                  <div class="prediction-name">Category confidence</div>
                  <div class="confidence-track"><div class="confidence-fill" style="width:{category_confidence:.1f}%"></div></div>
                  <div class="confidence-copy"><span>Model confidence</span><strong>{category_confidence:.1f}%</strong></div>
                  <div class="prediction-name" style="margin-top:.9rem">Priority confidence</div>
                  <div class="confidence-track"><div class="confidence-fill" style="width:{priority_confidence:.1f}%"></div></div>
                  <div class="confidence-copy"><span>Model confidence</span><strong>{priority_confidence:.1f}%</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="empty-output">The category and priority will appear here after prediction.</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("</section>", unsafe_allow_html=True)

    st.markdown('<section class="workspace-section"><h2>Batch Ticket Analysis</h2>', unsafe_allow_html=True)
    st.markdown('<div class="workspace-subtitle">Upload a CSV or Excel file to classify multiple tickets.</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload CSV or Excel", type=["csv", "xlsx", "xls"])

    frame = None
    upload_name = ""
    if uploaded is not None:
        frame, error = read_file(uploaded)
        upload_name = uploaded.name
        if error:
            st.error(error)
            return
    else:
        st.markdown('<div class="batch-surface"><div class="surface-label">Batch file</div><div style="color:#9aabc0">CSV, XLSX or XLS files are supported.</div></div>', unsafe_allow_html=True)
        st.button(
            "Use the 8-ticket demonstration file",
            use_container_width=True,
            on_click=load_demonstration_batch,
        )
        if "demo_batch_frame" in st.session_state:
            frame = st.session_state["demo_batch_frame"]
            upload_name = st.session_state.get("demo_batch_name", DEMO_CSV.name)

    if frame is None:
        st.markdown("</section>", unsafe_allow_html=True)
        return

    columns = list(frame.columns)
    subject_match = next((c for c in columns if str(c).lower() in ["subject", "title", "issue", "summary", "topic"]), columns[0])
    description_match = next((c for c in columns if str(c).lower() in ["description", "details", "body", "message", "text"]), columns[1] if len(columns) > 1 else columns[0])

    st.markdown(
        f"""
        <div class="summary-grid">
          <div class="summary-item"><div class="summary-label">Filename</div><div class="summary-value">{upload_name}</div></div>
          <div class="summary-item"><div class="summary-label">Tickets found</div><div class="summary-value">{len(frame):,}</div></div>
          <div class="summary-item"><div class="summary-label">Format</div><div class="summary-value">{upload_name.rsplit('.',1)[-1].upper()}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns(2)
    with left:
        subject_column = st.selectbox("Subject column", columns, index=columns.index(subject_match))
    with right:
        description_column = st.selectbox("Description column", columns, index=columns.index(description_match))

    if not st.button("Run Batch Prediction", type="primary", use_container_width=True):
        st.markdown("</section>", unsafe_allow_html=True)
        return

    texts = [
        (
            f"{str(row[subject_column]) if pd.notna(row[subject_column]) else ''} "
            f"{str(row[description_column]) if pd.notna(row[description_column]) else ''}"
        ).strip()
        for _, row in frame.iterrows()
    ]
    progress = st.progress(0, text="Preparing batch predictions...")
    try:
        prediction_rows = predict_batch(texts, tokenizer, model, device, progress)
    except Exception as exc:
        st.error(f"Batch prediction failed: {exc}")
        return
    progress.progress(1.0, text=f"Completed {len(prediction_rows):,} predictions")

    predictions = pd.DataFrame(prediction_rows)
    results = frame.copy()
    results["predicted_category"] = predictions["predicted_category"]
    results["category_confidence"] = predictions["category_confidence"].map(lambda value: f"{value:.2f}%")
    results["predicted_priority"] = predictions["predicted_priority"]
    results["priority_confidence"] = predictions["priority_confidence"].map(lambda value: f"{value:.2f}%")

    category_counts = predictions["predicted_category"].value_counts()
    priority_counts = predictions["predicted_priority"].value_counts().reindex(PRIORITIES, fill_value=0)
    st.markdown(
        f"""
        <div class="summary-grid">
          <div class="summary-item"><div class="summary-label">Tickets processed</div><div class="summary-value">{len(results):,}</div></div>
          <div class="summary-item"><div class="summary-label">Categories found</div><div class="summary-value">{len(category_counts)}</div></div>
          <div class="summary-item"><div class="summary-label">High priority</div><div class="summary-value">{int(priority_counts.get('high', 0))}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.markdown('<div class="chart-heading">Category distribution</div>', unsafe_allow_html=True)
        st.bar_chart(category_counts.rename("Tickets"), use_container_width=True)
    with chart_right:
        st.markdown('<div class="chart-heading">Priority distribution</div>', unsafe_allow_html=True)
        st.bar_chart(
            priority_counts.rename("Tickets").rename(index={"low": "Low", "medium": "Medium", "high": "High"}),
            use_container_width=True,
        )
    st.markdown('<div class="chart-heading" style="margin-top:1.2rem">Prediction results</div>', unsafe_allow_html=True)
    st.dataframe(results, use_container_width=True, hide_index=True)
    st.download_button(
        "Download results CSV",
        results.to_csv(index=False).encode("utf-8"),
        file_name="ticket_triage_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.markdown("</section>", unsafe_allow_html=True)


def main():
    if "page" not in st.session_state:
        st.session_state["page"] = "Overview"

    nav_left, nav_right = st.columns([3.2, 1.25], gap="small")
    with nav_left:
        st.markdown(
            '<div class="brand"><span class="brand-dot"></span>TICKET TRIAGE</div>',
            unsafe_allow_html=True,
        )
    with nav_right:
        overview_col, analysis_col = st.columns(2)
        with overview_col:
            overview_type = "primary" if st.session_state["page"] == "Overview" else "secondary"
            if st.button("Overview", type=overview_type, use_container_width=True, key="nav_overview"):
                st.session_state["page"] = "Overview"
                st.rerun()
        with analysis_col:
            analysis_type = "primary" if st.session_state["page"] == "Analyze Tickets" else "secondary"
            if st.button("Analyze Tickets", type=analysis_type, use_container_width=True, key="nav_analysis"):
                st.session_state["page"] = "Analyze Tickets"
                st.rerun()

    try:
        tokenizer, model, device = load_model_and_tokenizer()
    except Exception as exc:
        st.error(f"Could not load the application: {exc}")
        st.stop()

    if st.session_state["page"] == "Overview":
        render_overview()
    else:
        render_analysis(tokenizer, model, device)


if __name__ == "__main__":
    main()

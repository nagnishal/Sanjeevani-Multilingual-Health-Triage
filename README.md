# 🏥 Project Sanjeevani — Multilingual Health Triage Dashboard

> **Build with Gemma 4 Hackathon Submission — Track 2: "Sanjeevani"**  
> Voice-First Multilingual Primary Healthcare Triage (ESI Levels 1–5) for Rural Bharat

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Model](https://img.shields.io/badge/Model-gemini--3.6--flash-blue)](https://ai.google.dev)
[![Track](https://img.shields.io/badge/Track-2%20Sanjeevani-green)](.)
[![ESI Levels](https://img.shields.io/badge/ESI%20Levels-1--5%20Verified-brightgreen)](.)
[![Voice](https://img.shields.io/badge/Voice%20ASR%20%2B%20TTS-Active-orange)](.)

---

## 📌 About

**Project Sanjeevani** is an un-crashable, voice-first primary healthcare triage system engineered for rural populations across Bharat (specifically targeting regions like Warangal, Telangana, handling Hindi, Telugu, and mixed Hinglish/Teluglish dialects).

In rural India, over 65% of the population relies on primary healthcare centers (PHCs) with a doctor-to-patient ratio of 1:11,082. Language barriers, low literacy rates, and lack of immediate clinical assessment often delay critical emergency escalation. Project Sanjeevani bridges this gap by accepting informal, spoken symptom descriptions in native dialects and converting them into validated **Emergency Severity Index (ESI Levels 1–5)** clinical triage decisions with spoken audio responses in under 3 seconds.

---

## ✨ Features

- **🎙️ Voice-First Multilingual Intake**: Speech-to-text intake supporting Hindi (`hi-IN`), Telugu (`te-IN`), and Hinglish using Web Speech ASR with live real-time transcript streaming.
- **🏥 Clinical ESI Classification Matrix (Levels 1–5)**:
  - **ESI Level 1 (Resuscitation)**: Immediate life threats (severe chest pain, breathing failure, anaphylaxis) & mental health crisis hotline (Tele-MANAS 14416).
  - **ESI Level 2 (Emergent)**: High-risk emergencies (snakebite/envenomation, stroke symptoms, paralysis, sepsis).
  - **ESI Level 3 (Urgent)**: Urgent medical conditions (cancer symptoms, persistent high fevers 102°F+, severe vomiting) routed to nearest Primary Health Center (PHC).
  - **ESI Level 4 (Semi-Urgent)**: Stable localized injuries (twisted ankles, minor sprains/fractures) with clinic visit recommendations within 24 hours.
  - **ESI Level 5 (Non-Urgent)**: Mild self-limiting symptoms (cold, minor cough) with evidence-based home care guidance.
- **🚨 Red-Flag Emergency Override Protocol**: Life-threatening symptoms immediately bypass standard queue and trigger `trigger_emergency_escalation` (108 National Emergency Ambulance notification).
- **📍 Regional PHC Finder**: Connects ESI 3 & 4 patients to nearest Primary Health Centers with real doctor details, distances, operating hours, and contact numbers.
- **🔊 Spoken Audio Responses (TTS)**: High-quality gTTS text-to-speech engine returning base64 MP3 audio directly played back to the user in their spoken language.
- **⚠️ Mandatory Medical Safety Disclaimers**: Injects mandatory bilingual disclaimers (*"यह केवल प्रारंभिक जांच है, डॉक्टरी सलाह नहीं।"*) on all non-emergency outputs.
- **🛡️ Out-of-Domain Guardrails**: Filters out non-medical inputs (e.g., sports, politics, weather) with polite guidance to stick to health topics.

---

## 🛠️ What All We Used (Tech Stack)

### **AI & ML Engine**
- **Model**: `gemini-3.6-flash` via official `google-genai` Python SDK (`>=2.13.0`)
- **System Prompting**: Deterministic clinical ESI matrix with temperature `0.1`
- **Output Parser**: Greedy regex JSON extractor with trailing-comma sanitization & thinking-tag stripper

### **Backend & APIs**
- **Framework**: FastAPI (Primary REST Server) & Uvicorn (ASGI)
- **Legacy Server**: Flask (Backup engine)
- **TTS Engine**: `gTTS` (Google Text-to-Speech) for bilingual audio generation
- **Language Detection**: Zero-API Unicode character range analyzer (`\u0C00-\u0C7F` Telugu, `\u0900-\u097F` Hindi)

### **Frontend & UI**
- **Core**: Vanilla HTML5, CSS3, JavaScript (ES6+)
- **Typography**: Google Fonts (*Plus Jakarta Sans* & *JetBrains Mono*)
- **ASR**: Web Speech API (`SpeechRecognition` with live streaming input)
- **UI Design**: Modern Light-Mode Clinical Glassmorphism with Live Pipeline Inspector

---

## 📐 Pipeline Architecture

The system operates on a deterministic, un-crashable 6-stage execution flow:

```
[ Patient Voice / Text Input ]
              │
              ▼
[ Stage 1: Hard Emergency Override ] ──(Keyword Match)──► [ Immediate 108 Alert / Tele-MANAS ]
  • ESI 1 (Chest pain, choking)                            (Model Bypassed for Safety)
  • ESI 2 (Snakebite, stroke)
              │
              ▼ (No Hard Match)
[ Stage 2: Pre-Route Interceptor ]   ──(Rule Match)─────► [ ESI 3 PHC / ESI 4 Clinic / Guardrail ]
  • Cancer, TB, Pediatric fever                            (Model Bypassed for Speed)
              │
              ▼ (Ambiguous / Standard)
[ Stage 3: Live Gemini Triage ]
  • gemini-3.6-flash inference (temp=0.1)
              │
              ▼
[ Stage 4: Robust JSON Extraction ]
  • Strip <|think|> tags & parse outermost JSON braces
              │
              ▼
[ Stage 5: Native Tool Execution ]
  • trigger_emergency_escalation() OR find_nearby_phc()
              │
              ▼
[ Stage 6: TTS Audio Generation ] ──► [ Spoken Audio MP3 Base64 Output ]
```

---

## 📁 Project Structure

```
Sanjeevani-Multilingual-Health-Triage/
├── server.py                  # FastAPI server & 6-stage triage pipeline orchestrator
├── sanjeevani_engine.py       # Gemini 3.6 Flash engine, system prompts, JSON parsers
├── health_service.py          # PHC database lookup & 108 emergency escalation tools
├── speech_service.py          # gTTS text-to-speech audio generator
├── app.py                     # Flask backend fallback server
├── requirements.txt           # Python dependencies manifest
├── LICENSE                    # MIT Open Source License
├── WRITEUP.md                 # Detailed Kaggle Hackathon Technical Submission Paper
├── README.md                  # Project overview & documentation
├── static/
│   ├── index.html             # Clinical dashboard UI & pipeline inspector
│   ├── style.css              # Glassmorphism styling & emergency banners
│   └── app.js                 # Web Speech ASR & frontend triage integration
└── tests/
    └── test_sanjeevani_pipeline.py  # Unit test suite (ESI 1-5, emergency, disclaimers)
```

---

## 📥 Installation & Setup

### Prerequisites
- **Python**: Version `3.10` or higher
- **API Key**: Gemini API key from Google AI Studio

### Step 1: Clone the Repository
```bash
git clone https://github.com/nagnishal/Sanjeevani-Multilingual-Health-Triage.git
cd Sanjeevani-Multilingual-Health-Triage
```

### Step 2: Create and Activate Virtual Environment
```bash
# Create virtual environment
python3 -m venv .venv

# Activate on macOS/Linux
source .venv/bin/activate

# Activate on Windows
# .venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variable
Set your `GEMINI_API_KEY`:
```bash
export GEMINI_API_KEY="your_gemini_api_key_here"
```

### Step 5: Run Automated Tests
Verify that all clinical boundaries and triage pipelines pass:
```bash
python3 -m unittest tests/test_sanjeevani_pipeline.py
```

### Step 6: Start the Server
Launch the FastAPI triage server on port `8080`:
```bash
python3 server.py 8080
```

Open your browser and navigate to:
```
http://localhost:8080
```

---

## 📜 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for more information.

---

## 🤝 Acknowledgments & Credits

- **Google DeepMind & Kaggle**: Build with Gemma 4 Hackathon
- **Emergency Severity Index (ESI)**: AHRQ Clinical Triage Framework
- **National Health Mission (NHM)**: Primary Health Center (PHC) routing guidelines for Bharat

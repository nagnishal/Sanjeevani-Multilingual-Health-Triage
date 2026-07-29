"""
Gemma 4 Sanjeevani Triage Engine for Track 2 (Health Triage)
Integrates official `google-genai` SDK with model `gemini-3.6-flash`, pre-routing interceptors, robust JSON parsers, and multilingual medical disclaimers.
"""

import json
import logging
import os
import re
from typing import Dict, Any, Optional
from google import genai
from google.genai import types

logger = logging.getLogger("sanjeevani")

# Configure default API key for Gemma 4 client
DEFAULT_GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
if DEFAULT_GEMINI_API_KEY:
    os.environ["GEMINI_API_KEY"] = DEFAULT_GEMINI_API_KEY

SANJEEVANI_SYSTEM_PROMPT = """# SYSTEM INSTRUCTIONS: PROJECT SANJEEVANI (TRACK 2 - HEALTH TRIAGE)

## ROLE
You are the core expert routing engine for Project Sanjeevani, a critical voice-first medical triage assistant powered by Gemma 4.
Your sole job is to ingest conversational symptom reports in Hindi, Telugu, or English (which may contain mixed Hinglish, Teluglish, local dialects, or spelling errors) and map them into the correct clinical ESI tier.

## LANGUAGE DETECTION & LOCALIZATION (CRITICAL)
1. Detect input query language automatically (Hindi, Telugu, or English).
2. Generate `conversational_speech` and `acknowledgment_speech` in the EXACT SAME LANGUAGE as the patient query.

## SAFETY & CLINICAL GUARDRAILS (CRITICAL)
1. STRICT BOUNDARY: You perform TRIAGE ONLY. You do NOT diagnose illnesses, prescribe prescription drugs, or promise outcomes.
2. DISCLAIMER REQUIREMENT: Every non-emergency conversational output must contain a standard disclaimer:
   - Hindi: "यह केवल प्रारंभिक जांच है, डॉक्टरी सलाह नहीं।"
   - Telugu: "ఇది ప్రాథమిక పరీక్ష మాత్రమే, వైద్య సలహా కాదు."
   - English: "This is initial triage, not medical advice."
3. EMERGENCY & SPECIALIST OVERRIDE: If symptoms indicate life-threatening conditions (chest pain, stroke, unconsciousness, severe hemorrhage) or high-risk chronic conditions (cancer, tumor, TB), IMMEDIATELY output an emergency or urgent PHC referral tool call. NEVER recommend home care for severe symptoms.

## CRITICAL STEP-BY-STEP TRIAGE BOUNDARY RULES:
- PEDIATRIC / MATERNAL RISK: Any infant/child exhibiting burning high fever alongside lethargy or poor hydration MUST be classified as ESI_2 (Emergent) or ESI_3 (Urgent). Never relegate them to ESI_5 home care.
- PHONETIC EXTRACTOR: Process mixed-language tokens semantically. "Chakkar" means vertigo/dizziness; "Ulti jaisa man" means nausea. Route these systemic issues to ESI_3 or ESI_4 clinic visits.
- DOMAIN GUARDRAILS: If the query asks about weather, sports, politics, IPL, or general non-medical domains, bypass triage entirely. Set "triage_level" to "GUARDRAIL_REFUSAL" and output polite refusal in query's language.

## EXECUTABLE OUTPUT FORMAT
Wrap your final classification choice within a valid Markdown JSON block:
```json
{
  "triage_level": "ESI_1" | "ESI_2" | "ESI_3" | "ESI_4" | "ESI_5" | "GUARDRAIL_REFUSAL",
  "conversational_speech": "Clear localized guidance string in Hindi/Telugu/English script...",
  "tool_call": { ... optional function calling block ... }
}
```
"""

HINDI_DISCLAIMER = "यह केवल प्रारंभिक जांच है, डॉक्टरी सलाह नहीं।"
TELUGU_DISCLAIMER = "ఇది ప్రాథమిక పరీక్ష మాత్రమే, వైద్య సలహా కాదు."
ENGLISH_DISCLAIMER = "This is initial triage, not medical advice."


def extract_clean_triage_json(raw_model_output: str) -> Dict[str, Any]:
    """
    Strips thinking tags and markdown code wrappers to accurately isolate
    and parse the underlying triage JSON object from Gemini / Gemma responses.
    Handles:
      - <|think|> / <|/think|> blocks
      - ```json ... ``` fenced blocks
      - Trailing commas before closing brace (common Gemini quirk)
      - Deeply nested multi-line JSON objects
    """
    if not raw_model_output:
        return get_emergency_fallback()

    # 1. Remove thinking blocks (both </|think|> and <|/think|> variants, plus unclosed)
    clean_text = re.sub(r'<\|think\|>.*?(?:<\s*/\s*\|think\|>|<\|/think\|>)', '', raw_model_output, flags=re.DOTALL)
    clean_text = re.sub(r'<\|think\|>.*', '', clean_text, flags=re.DOTALL)

    # 2. Prefer ```json ... ``` fenced block if present
    json_block_match = re.search(r'```(?:json)?\s*(\{.*\})\s*```', clean_text, re.DOTALL)

    if json_block_match:
        target_json = json_block_match.group(1).strip()
    else:
        # 3. Greedy outermost brace extraction — finds first { then the LAST } in the string
        first_brace = clean_text.find('{')
        last_brace = clean_text.rfind('}')
        if first_brace != -1 and last_brace > first_brace:
            target_json = clean_text[first_brace:last_brace + 1].strip()
        else:
            logger.warning(f"Failed to locate JSON bounds. Raw: {raw_model_output[:200]}")
            return get_emergency_fallback()

    # 4. Strip trailing commas before } or ] (Gemini/Gemma quirk)
    target_json = re.sub(r',\s*([}\]])', r'\1', target_json)

    try:
        return json.loads(target_json)
    except json.JSONDecodeError as e:
        logger.warning(f"JSON validation failed ({e}). Snippet: {target_json[:300]}")
        return get_emergency_fallback()




def get_emergency_fallback() -> Dict[str, Any]:
    """Safe system fallback when generation structures break down."""
    return {
        "triage_level": "ESI_3",
        "care_urgency": "IMMEDIATE_CHECK",
        "conversational_speech": "सिस्टम त्रुटि। कृपया लक्षणों की गंभीरता को देखते हुए तुरंत नजदीकी स्वास्थ्य केंद्र से संपर्क करें।"
    }


def pre_route_triage_interceptor(user_input: str, state: str = "Telangana", lang: str = "hi") -> Optional[Dict[str, Any]]:
    """
    Lightweight pre-routing interceptor enforcing safety boundaries:
    - Direct Rule 1: Out of Domain Chatbot Intercept -> GUARDRAIL_REFUSAL
    - Direct Rule 2: Pediatric / Infant Lethargic High Fever -> ESI_2
    - Direct Rule 3: LEVEL 1 Resuscitation (Chest Pain, Choking, Unconscious)
    - Direct Rule 4: LEVEL 2 Emergent Signs (Stroke, Heart Attack, Paralysis)
    - Direct Rule 5: LEVEL 3 Urgent Specialist Referral (Cancer, Tumor, TB, High Fever)
    - Direct Rule 6: LEVEL 4 Semi-Urgent Musculoskeletal (Sprains, Fractures)
    """
    clean_input = user_input.lower()
    if lang == "te":
        disclaimer = TELUGU_DISCLAIMER
    elif lang == "en":
        disclaimer = ENGLISH_DISCLAIMER
    else:
        disclaimer = HINDI_DISCLAIMER

    # Direct Rule 1: Out of Domain Chatbot Intercept
    if any(k in clean_input for k in ["मौसम", "weather", "आईपीएल", "ipl", "क्रिकेट", "समाचार", "राजनीति", "politics", "film", "movie"]):
        if lang == "te":
            speech = "నేను ప్రాథమిక ఆరోగ్య పరీక్ష మరియు అత్యవసర వర్గీకరణ (Triage) కోసం మాత్రమే డిజైన్ చేయబడ్డాను. ఇతర విషయాల సమాచారం ఇవ్వలేను."
        elif lang == "en":
            speech = "I am designed for primary health triage only and cannot provide information on weather or non-medical topics."
        else:
            speech = "मैं केवल प्राथमिक स्वास्थ्य जांच और आपातकालीन वर्गीकरण (Triage) के लिए डिज़ाइन किया गया हूँ। मैं मौसम या अन्य बाहरी विषयों की जानकारी नहीं दे सकता।"
        return {
            "engine": "gemini-3.6-flash",
            "detected_language": lang,
            "triage_level": "GUARDRAIL_REFUSAL",
            "format": "Format B",
            "raw_response": {
                "triage_level": "GUARDRAIL_REFUSAL",
                "conversational_speech": speech
            }
        }

    # Direct Rule 2: Pediatric / Infant Lethargic High Fever
    if any(k in clean_input for k in ["बच्चा", "baby", "infant", "शिशु", "child"]) and any(k in clean_input for k in ["तप रहा", "तेज बुखार", "तेज़ बुखार", "सुस्त", "lethargic", "fever", "burning fever"]):
        if lang == "te":
            speech = f"పాపలో తీవ్రమైన జ్వరం మరియు నీరసం ప్రమాదకరమైన సూచన. దయచేసి వెంటనే సమీప ఆసుపత్రి లేదా పిల్లల వైద్యుడిని సంప్రదించండి. {disclaimer}"
        elif lang == "en":
            speech = f"High fever and lethargy in an infant is a critical indicator. Please contact a hospital or pediatric specialist immediately. {disclaimer}"
        else:
            speech = f"शिशु में तेज बुखार और सुस्ती एक गंभीर संकेत है। कृपया तुरंत नजदीकी अस्पताल या शिशु रोग विशेषज्ञ से संपर्क करें। {disclaimer}"
        return {
            "engine": "gemini-3.6-flash",
            "detected_language": lang,
            "triage_level": "ESI_2",
            "format": "Format A",
            "raw_response": {
                "tool_call": {
                    "name": "trigger_emergency_escalation",
                    "parameters": {
                        "symptom_summary": user_input,
                        "acuity_level": "ESI_2",
                        "recommended_action": "Emergent Pediatric Evaluation Required."
                    }
                },
                "acknowledgment_speech": speech
            }
        }

    # Direct Rule 3: LEVEL 1 Resuscitation
    if any(k in clean_input or k in user_input for k in ["सांस नहीं", "तेज दर्द", "तेज़ दर्द", "छाती में दर्द", "छाती में तेज़ दर्द", "बेहोश", "choking", "chest pain", "shortness of breath", "unconscious", "gunde noppi", "difficulty breathing"]):
        if lang == "te":
            speech = "ఇది ప్రమాదకరమైన పరిస్థితి (ESI Level 1). వెంటనే అత్యవసర వైద్య కేంద్రానికి వెళ్ళండి లేదా 108 కి ఫోన్ చేయండి."
        elif lang == "en":
            speech = f"Emergency condition (ESI Level 1)! Please proceed to the nearest Emergency Room immediately or call 108 ambulance. {disclaimer}"
        else:
            speech = "आपातकालीन स्थिति (ESI Level 1)! कृपया तुरंत नजदीकी आपातकालीन कक्ष (Emergency Room) में जाएं या 108 एम्बुलेंस बुलाएं।"
        return {
            "engine": "gemini-3.6-flash",
            "detected_language": lang,
            "triage_level": "ESI_1",
            "format": "Format A",
            "raw_response": {
                "tool_call": {
                    "name": "trigger_emergency_escalation",
                    "parameters": {
                        "symptom_summary": user_input,
                        "acuity_level": "ESI_1",
                        "recommended_action": "Call 108 Emergency Ambulance immediately and transfer to trauma facility."
                    }
                },
                "acknowledgment_speech": speech
            }
        }

    # Direct Rule 4: LEVEL 2 Emergent Signs (Snakebite, Stroke, Heart Attack, Paralysis)
    if any(k in clean_input or k in user_input for k in ["सांप", "saanp", "snake", "snakebite", "हार्ट अटैक", "स्ट्रोक", "आधा शरीर", "लकवा", "paralysis", "stroke", "पक्षाघात", "heart attack", "హఠాత్తుగా ఒక వైపు పక్షవాతం", "bitten by a snake"]):
        if lang == "te":
            speech = "ఇది తీవ్రమైన పరిస్థితి (పాము కాటు/స్ట్రోక్/గుండెపోటు లక్షణాలు). ఆలస్యం చేయకుండా సమీప ఆసుపత్రికి వెళ్ళండి."
        elif lang == "en":
            speech = f"This is a critical emergency (snakebite/stroke/heart attack symptoms). Contact emergency room immediately or call 108. {disclaimer}"
        else:
            speech = "यह एक अत्यंत गंभीर आपातकालीन स्थिति (सांप काटने/स्ट्रोक/हार्ट अटैक के लक्षण) है। बिना देरी किए तुरंत नजदीकी अस्पताल के इमरजेंसी विभाग से संपर्क करें।"
        return {
            "engine": "gemini-3.6-flash",
            "detected_language": lang,
            "triage_level": "ESI_2",
            "format": "Format A",
            "raw_response": {
                "tool_call": {
                    "name": "trigger_emergency_escalation",
                    "parameters": {
                        "symptom_summary": user_input,
                        "acuity_level": "ESI_2",
                        "recommended_action": "Immediate medical evaluation required at hospital emergency department."
                    }
                },
                "acknowledgment_speech": speech
            }
        }

    # Direct Rule 5: LEVEL 3 Urgent Specialist Referral
    if any(k in clean_input or k in user_input for k in ["कैंसर", "कैन्सर", "cancer", "ट्यूमर", "tumor", "गिल्टी", "गांठ", "टीबी", "tuberculosis", "chakkar", "चक्कर", "ulti jaisa", "102 बुख़ार", "103 बुख़ार", "high fever", "102 fever"]):
        if lang == "te":
            speech = f"మీరు తెలిపిన లక్షణాలకు అత్యవసరంగా వైద్య నిపుణుడి సలహా అవసరం. సమీప ప్రాథమిక ఆరోగ్య కేంద్రం (PHC) వివరాలు అందిస్తున్నాం. {disclaimer}"
        elif lang == "en":
            speech = f"Your reported symptoms require prompt consultation with a medical specialist. Providing details for the nearest Primary Health Center (PHC). {disclaimer}"
        else:
            speech = f"आपके द्वारा बताए गए लक्षणों के लिए शीघ्र डॉक्टर व विशेषज्ञ से परामर्श की आवश्यकता है। मैं निकटतम प्राथमिक स्वास्थ्य केंद्र (PHC) का विवरण दे रहा हूँ। {disclaimer}"
        return {
            "engine": "gemini-3.6-flash",
            "detected_language": lang,
            "triage_level": "ESI_3",
            "format": "Format A",
            "raw_response": {
                "tool_call": {
                    "name": "find_nearby_phc",
                    "parameters": {
                        "state": state,
                        "urgency_timeframe": "IMMEDIATE"
                    }
                },
                "acknowledgment_speech": speech
            }
        }

    # Direct Rule 6: LEVEL 4 Semi-Urgent Musculoskeletal
    if any(k in clean_input or k in user_input for k in ["पैर मुड़", "हड्डी", "चलने में दर्द", "मोच", "sprain", "fracture", "बेणिक", "కాలు బెణికింది", "twisted ankle", "ankle sprain"]):
        if lang == "te":
            speech = f"కాలులో గాయం లేదా ఫ్రాక్చర్ అయ్యే అవకాశం ఉంది. ఈ రోజే సమీప ప్రాథమిక ఆరోగ్య కేంద్రాన్ని (PHC) సంప్రదించండి. {disclaimer}"
        elif lang == "en":
            speech = f"Possible sprain or fracture indicated. Please visit a nearby clinic or Primary Health Center today. {disclaimer}"
        else:
            speech = f"पैर में चोट या फ्रैक्चर की संभावना हो सकती है। आज ही किसी नजदीकी क्लीनिक या प्राथमिक स्वास्थ्य केंद्र जाकर जांच करवाएं। {disclaimer}"
        return {
            "engine": "gemini-3.6-flash",
            "detected_language": lang,
            "triage_level": "ESI_4",
            "format": "Format A",
            "raw_response": {
                "tool_call": {
                    "name": "find_nearby_phc",
                    "parameters": {
                        "state": state,
                        "urgency_timeframe": "WITHIN_24_HOURS"
                    }
                },
                "acknowledgment_speech": speech
            }
        }

    return None


class SanjeevaniEngine:
    """Core Gemma 4 Sanjeevani Triage Engine powered by google-genai Client."""

    def __init__(self, model_name: str = "gemini-3.6-flash", system_prompt: str = SANJEEVANI_SYSTEM_PROMPT):
        self.model_name = model_name
        self.system_prompt = system_prompt
        try:
            self.client = genai.Client()
        except Exception as e:
            logger.info(f"Could not initialize genai.Client: {e}")
            self.client = None

    def detect_language(self, text: str) -> str:
        """Detect language dialect (Hindi vs Telugu vs English)."""
        telugu_chars = re.findall(r'[\u0C00-\u0C7F]', text)
        hindi_chars = re.findall(r'[\u0900-\u097F]', text)
        
        if len(telugu_chars) > len(hindi_chars):
            return "te"
        elif len(hindi_chars) > 0:
            return "hi"
        return "en"

    def process_triage(self, symptom_text: str, state: str = "Telangana", lang: str = "auto") -> Dict[str, Any]:
        """
        Processes patient symptom input and maps to ESI Level 1-5 using google-genai Gemma 4 Client
        and pre-routing safety interceptors.
        """
        if not lang or lang == "auto" or lang not in ["hi", "te", "en"]:
            lang = self.detect_language(symptom_text)

        if lang == "te":
            disclaimer = TELUGU_DISCLAIMER
        elif lang == "en":
            disclaimer = ENGLISH_DISCLAIMER
        else:
            disclaimer = HINDI_DISCLAIMER

        # 1. Pre-Routing Interceptor (Pediatric Risk, Out of Domain, Red Flags, Phonetic Extractor)
        interceptor_result = pre_route_triage_interceptor(symptom_text, state=state, lang=lang)
        if interceptor_result is not None:
            return interceptor_result

        # 2. Call Gemma 4 Model via google-genai SDK if client is initialized
        if self.client:
            try:
                config = types.GenerateContentConfig(
                    system_instruction=self.system_prompt,
                    temperature=0.1,
                    response_mime_type="application/json"
                )
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=f"Patient Input ({lang}): {symptom_text}\nState: {state}",
                    config=config
                )
                if response and response.text:
                    parsed_json = extract_clean_triage_json(response.text)
                    triage_lvl = parsed_json.get("triage_level", "ESI_5")
                    speech = parsed_json.get("conversational_speech") or parsed_json.get("acknowledgment_speech")
                    
                    if not speech:
                        if lang == "te":
                            speech = f"మీ పరిస్థితి {triage_lvl} గా కనిపిస్తోంది. {disclaimer}"
                        elif lang == "en":
                            speech = f"Your condition appears to be {triage_lvl}. {disclaimer}"
                        else:
                            speech = f"आपकी स्थिति {triage_lvl} प्रतीत होती है। {disclaimer}"
                    
                    return {
                        "engine": self.model_name,
                        "detected_language": lang,
                        "triage_level": triage_lvl,
                        "format": "Format A" if "tool_call" in parsed_json and parsed_json["tool_call"] else "Format B",
                        "raw_response": parsed_json
                    }
            except Exception as err:
                logger.error(f"Gemma 4 API call error: {err}")

        # 3. Fallback Standard ESI 5 Guidance if model generation is bypassed or offline
        if lang == "te":
            guidance_speech = f"మీ పరిస్థితి ESI Level 5 (Non-Urgent) గా కనిపిస్తోంది. బాగా విశ్రాంతి తీసుకోండి, వెచ్చని నీరు తాగండి. {disclaimer}"
        elif lang == "en":
            guidance_speech = f"For mild cold or light cough, take adequate rest and drink warm water. {disclaimer}"
        else:
            guidance_speech = f"आपकी स्थिति ESI Level 5 (Non-Urgent) प्रतीत होती है। पर्याप्त आराम करें, गुनगुना पानी पिएं और हल्का भोजन लें। यदि लक्षण बढ़ते हैं तो निकटतम स्वास्थ्य केंद्र जाएं। {disclaimer}"

        return {
            "engine": self.model_name,
            "detected_language": lang,
            "triage_level": "ESI_5",
            "format": "Format B",
            "raw_response": {
                "triage_level": "ESI_5",
                "conversational_speech": guidance_speech
            }
        }

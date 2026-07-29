document.addEventListener('DOMContentLoaded', () => {
    // Helper function to safely get element by multiple ID fallbacks
    const getEl = (...ids) => {
        for (const id of ids) {
            const el = document.getElementById(id);
            if (el) return el;
        }
        return null;
    };

    // UI Elements
    const emergencyBanner = getEl('emergency-banner');
    const emergencyTitle = getEl('emergency-title');
    const emergencyDesc = getEl('emergency-desc');

    // Controls
    const micBtn = getEl('mic-btn');
    const micLabel = getEl('mic-label');
    const symptomInput = getEl('symptom-input', 'user-text-input');
    const processBtn = getEl('process-btn', 'send-btn');
    const presetBtns = document.querySelectorAll('.preset-btn');
    const languageSelect = getEl('language-select');

    // Pipeline inspector elements
    const asrOutput = getEl('asr-output');
    const asrStatus = getEl('asr-status');
    const gemmaOutput = getEl('gemma-output');
    const gemmaStatus = getEl('gemma-status');
    const toolOutput = getEl('tool-output');
    const toolStatus = getEl('tool-status');
    const ttsText = getEl('tts-text');
    const ttsPlayer = getEl('tts-player', 'tts-audio');
    const ttsStatus = getEl('tts-status');

    // Ledger elements
    const ledgerEsiLevel = getEl('ledger-esi-level', 'health-esi');
    const ledgerUrgency = getEl('ledger-urgency', 'health-urgency');
    const ledgerFacility = getEl('ledger-facility', 'health-phc');
    const healthDisclaimer = getEl('health-disclaimer');

    let isRecording = false;
    let recognition = null;
    let finalSpeechTranscript = "";

    function getSelectedLanguage() {
        return languageSelect ? languageSelect.value : 'auto';
    }

    function updateASRLanguage() {
        if (!recognition) return;
        const sel = getSelectedLanguage();
        if (sel === 'te') {
            recognition.lang = 'te-IN';
        } else if (sel === 'en') {
            recognition.lang = 'en-IN';
        } else {
            recognition.lang = 'hi-IN';
        }
    }

    if (languageSelect) {
        languageSelect.addEventListener('change', () => {
            updateASRLanguage();
            if (symptomInput) {
                const val = languageSelect.value;
                if (val === 'en') {
                    symptomInput.placeholder = "Describe symptoms in English... (e.g. severe chest pain)";
                } else if (val === 'te') {
                    symptomInput.placeholder = "లక్షణాలను వివరించండి... (ఉదా: ఛాతీలో తీవ్రమైన నొప్పి)";
                } else {
                    symptomInput.placeholder = "Describe symptoms in Hindi, Telugu, or English... (e.g. छाती में तेज़ दर्द)";
                }
            }
        });
    }

    // Web Speech ASR initialization
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (SpeechRecognition) {
        recognition = new SpeechRecognition();
        recognition.continuous = false;
        recognition.interimResults = true; // Enables live real-time typing in input box as user speaks
        updateASRLanguage();

        recognition.onstart = () => {
            isRecording = true;
            finalSpeechTranscript = "";
            updateASRLanguage();
            if (micBtn) micBtn.classList.add('recording');
            const selLang = getSelectedLanguage();
            const langLabel = selLang === 'en' ? 'English' : (selLang === 'te' ? 'Telugu' : 'Hindi / Telugu / English');
            if (micLabel) micLabel.textContent = `Listening... Speak symptoms in ${langLabel}`;
            if (symptomInput) {
                symptomInput.value = "";
                symptomInput.placeholder = "Listening live...";
            }
            if (asrStatus) {
                asrStatus.textContent = "Recording Speech...";
                asrStatus.style.color = "#D97706";
            }
        };

        recognition.onresult = (event) => {
            let interimTranscript = "";
            for (let i = event.resultIndex; i < event.results.length; ++i) {
                const transcriptChunk = event.results[i][0].transcript;
                if (event.results[i].isFinal) {
                    finalSpeechTranscript += transcriptChunk;
                } else {
                    interimTranscript += transcriptChunk;
                }
            }

            // Immediately display whatever the user speaks directly inside the input box (#symptom-input)
            const currentLiveText = (finalSpeechTranscript + " " + interimTranscript).trim();
            if (symptomInput && currentLiveText) {
                symptomInput.value = currentLiveText;
            }
            if (micLabel && currentLiveText) {
                micLabel.textContent = `Hearing: "${currentLiveText}"`;
            }
        };

        recognition.onerror = (event) => {
            console.warn("Speech Recognition Error:", event.error);
            if (micLabel) micLabel.textContent = `ASR Notice: ${event.error}. Use preset buttons or type below.`;
            stopRecording();
        };

        recognition.onend = () => {
            stopRecording();
            const textToProcess = symptomInput ? symptomInput.value.trim() : "";
            if (textToProcess) {
                processPipeline(textToProcess);
            }
        };
    } else {
        if (micLabel) micLabel.textContent = "Web Speech ASR not supported in browser. Use clinical presets or text input below.";
    }

    function stopRecording() {
        isRecording = false;
        if (micBtn) micBtn.classList.remove('recording');
        if (micLabel && symptomInput && !symptomInput.value) {
            micLabel.textContent = "Tap Mic to Speak or select an ESI Clinical Preset below";
        }
    }

    if (micBtn) {
        micBtn.addEventListener('click', () => {
            if (!recognition) {
                alert("Speech recognition is not supported in this browser. Please use text input or clinical presets.");
                return;
            }
            if (isRecording) {
                recognition.stop();
                stopRecording();
            } else {
                try {
                    updateASRLanguage();
                    recognition.start();
                } catch (e) {
                    console.log("Recognition start info:", e);
                }
            }
        });
    }

    if (processBtn) {
        processBtn.addEventListener('click', () => {
            const query = symptomInput ? symptomInput.value.trim() : '';
            if (query) {
                processPipeline(query);
            }
        });
    }

    if (symptomInput) {
        symptomInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                const query = symptomInput.value.trim();
                if (query) {
                    processPipeline(query);
                }
            }
        });
    }

    presetBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const text = btn.getAttribute('data-text');
            const lang = btn.getAttribute('data-lang') || 'auto';
            if (symptomInput) symptomInput.value = text;
            if (languageSelect && lang !== 'auto') {
                languageSelect.value = lang;
                updateASRLanguage();
            }
            processPipeline(text, lang);
        });
    });

    async function processPipeline(inputText, langOverride) {
        // Reset emergency banner
        if (emergencyBanner) emergencyBanner.classList.add('hidden');

        const selectedLang = langOverride || getSelectedLanguage();

        // Step 1: ASR Status
        if (asrOutput) asrOutput.textContent = `[Symptom Input (${selectedLang})]: "${inputText}"`;
        if (asrStatus) {
            asrStatus.textContent = "Completed";
            asrStatus.style.color = "#059669";
        }

        // Step 2: Gemma 4 Status
        if (gemmaStatus) {
            gemmaStatus.textContent = "Evaluating ESI Triage...";
            gemmaStatus.style.color = "#D97706";
        }
        if (gemmaOutput) gemmaOutput.textContent = "// Gemma 4 Sanjeevani evaluating clinical priority...";

        // Step 3: Tool Status
        if (toolStatus) {
            toolStatus.textContent = "Pending";
            toolStatus.style.color = "#64748B";
        }
        if (toolOutput) toolOutput.textContent = "// Waiting for triage classification...";

        // Step 4: TTS Status
        if (ttsStatus) {
            ttsStatus.textContent = "Pending";
            ttsStatus.style.color = "#64748B";
        }
        if (ttsText) ttsText.textContent = "...";
        if (ttsPlayer) {
            ttsPlayer.pause();
            ttsPlayer.removeAttribute('src');
            ttsPlayer.style.display = "none";
        }

        try {
            const response = await fetch('/api/triage', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: inputText, state: "Telangana", language: selectedLang })
            });

            const data = await response.json();
            renderTriageResults(data);
        } catch (err) {
            console.error("Triage Pipeline Error:", err);
            if (gemmaStatus) {
                gemmaStatus.textContent = "Error";
                gemmaStatus.style.color = "#DC2626";
            }
            if (gemmaOutput) gemmaOutput.textContent = `Error connecting to triage server: ${err.message}`;
        }
    }

    function renderTriageResults(data) {
        const gemmaRes = data.gemma_response || {};
        const lang = gemmaRes.detected_language || data.detected_language || getSelectedLanguage();

        const disclaimerText = lang === 'te'
            ? "ఇది ప్రాథమిక పరీక్ష మాత్రమే, వైద్య సలహా కాదు."
            : (lang === 'en' ? "This is initial triage, not medical advice." : "यह केवल प्रारंभिक जांच है, डॉक्टरी सलाह नहीं।");

        // 1. Gemma Triage Engine Step
        if (gemmaStatus) {
            gemmaStatus.textContent = `Assigned (${data.triage_level || 'Evaluated'}) [${lang.toUpperCase()}]`;
            gemmaStatus.style.color = data.triage_level === 'GUARDRAIL_REFUSAL' ? "#2563EB" : "#059669";
        }
        if (gemmaOutput) gemmaOutput.textContent = JSON.stringify(gemmaRes.raw_response || gemmaRes, null, 2);

        // 2. Tool Execution / Escalation Step
        if (data.tool_result) {
            const tr = data.tool_result;
            if (toolStatus) {
                toolStatus.textContent = `Executed (${tr.function_called})`;
                toolStatus.style.color = "#059669";
            }
            if (toolOutput) toolOutput.textContent = JSON.stringify(tr, null, 2);

            if (tr.function_called === "trigger_emergency_escalation") {
                // Flash Red Emergency Banner
                if (emergencyBanner) emergencyBanner.classList.remove('hidden');
                if (emergencyTitle) emergencyTitle.textContent = `EMERGENCY DISPATCH ACTIVATED (${tr.acuity_level || 'ESI Level 1'})`;
                if (emergencyDesc) emergencyDesc.textContent = `${tr.symptom_summary} — ${tr.recommended_action}`;

                if (ledgerEsiLevel) {
                    ledgerEsiLevel.textContent = `${tr.acuity_level} (Resuscitation Emergency)`;
                    ledgerEsiLevel.style.color = "#DC2626";
                }
                if (ledgerUrgency) ledgerUrgency.textContent = "IMMEDIATE_108_DISPATCH";
                if (ledgerFacility) ledgerFacility.textContent = `${tr.nearest_trauma_center} | Helpline: 108`;
                if (healthDisclaimer) {
                    healthDisclaimer.textContent = lang === 'en'
                        ? "Emergency situation! 108 Ambulance dispatched immediately."
                        : (lang === 'te' ? "ఇది అత్యవసర పరిస్థితి! 108 అంబులెన్స్ వెంటనే పిలవబడింది." : "यह गंभीर आपातकालीन स्थिति है! 108 एम्बुलेंस तुरंत बुलाई गई है।");
                }
            } else if (tr.function_called === "find_nearby_phc") {
                const phc = tr.nearest_phc || {};
                if (ledgerEsiLevel) {
                    ledgerEsiLevel.textContent = `${data.triage_level || 'ESI_3'} (Urgent PHC Referral)`;
                    ledgerEsiLevel.style.color = "#D97706";
                }
                if (ledgerUrgency) ledgerUrgency.textContent = tr.urgency_timeframe || "WITHIN_24_HOURS";
                if (ledgerFacility) ledgerFacility.textContent = `${phc.name || 'Primary Health Center'} (${phc.distance_km || 5} km) - ${phc.medical_officer || 'Doctor On Duty'}`;
                if (healthDisclaimer) healthDisclaimer.textContent = disclaimerText;
            }
        } else {
            // Format B Direct Response or Guardrail Refusal
            if (data.triage_level === 'GUARDRAIL_REFUSAL') {
                if (toolStatus) {
                    toolStatus.textContent = "Refused (Out-of-Domain)";
                    toolStatus.style.color = "#2563EB";
                }
                if (toolOutput) toolOutput.textContent = "// Domain Guardrail Activated: Request outside primary health triage scope.";

                if (ledgerEsiLevel) {
                    ledgerEsiLevel.textContent = "GUARDRAIL_REFUSAL (Out-of-Domain Query)";
                    ledgerEsiLevel.style.color = "#2563EB";
                }
                if (ledgerUrgency) ledgerUrgency.textContent = "NON_MEDICAL_QUERY";
                if (ledgerFacility) ledgerFacility.textContent = "Domain Guardrail Active: Primary Health Triage Only";
                if (healthDisclaimer) {
                    healthDisclaimer.textContent = lang === 'en'
                        ? "Designed for primary health triage only."
                        : (lang === 'te' ? "నేను ప్రాథమిక ఆరోగ్య వర్గీకరణ కోసం మాత్రమే డిజైన్ చేయబడ్డాను." : "मैं केवल प्राथमिक स्वास्थ्य जांच के लिए डिज़ाइन किया गया हूँ।");
                }
            } else {
                if (toolStatus) {
                    toolStatus.textContent = "N/A (Format B Guidance)";
                    toolStatus.style.color = "#64748B";
                }
                if (toolOutput) toolOutput.textContent = "// Format B: Home Care Guidance with mandatory medical disclaimer issued directly.";

                if (ledgerEsiLevel) {
                    ledgerEsiLevel.textContent = `${data.triage_level || 'ESI_5'} (Non-Urgent Home Care)`;
                    ledgerEsiLevel.style.color = "#059669";
                }
                if (ledgerUrgency) ledgerUrgency.textContent = "HOME_CARE_MONITORING";
                if (ledgerFacility) ledgerFacility.textContent = "No immediate hospital visit required. Monitor symptoms at home.";
                if (healthDisclaimer) healthDisclaimer.textContent = disclaimerText;
            }
        }

        // 3. TTS Step & Audio Player
        if (ttsText) ttsText.textContent = data.spoken_text || "...";
        if (ttsStatus) {
            ttsStatus.textContent = "Ready";
            ttsStatus.style.color = "#059669";
        }

        if (data.audio_base64 && data.audio_base64.length > 100) {
            if (ttsPlayer) {
                ttsPlayer.style.display = "block";
                ttsPlayer.src = `data:audio/mp3;base64,${data.audio_base64}`;
                ttsPlayer.play().catch(e => {
                    console.log("Autoplay policy notice:", e);
                    speakBrowserTTS(data.spoken_text, lang);
                });
            }
        } else {
            if (ttsPlayer) {
                ttsPlayer.removeAttribute('src');
                ttsPlayer.style.display = "none";
            }
            speakBrowserTTS(data.spoken_text, lang);
        }
    }

    function speakBrowserTTS(text, lang) {
        if (!text || !('speechSynthesis' in window)) return;
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.lang = lang === 'te' ? 'te-IN' : (lang === 'en' ? 'en-US' : 'hi-IN');
        window.speechSynthesis.speak(utterance);
    }
});

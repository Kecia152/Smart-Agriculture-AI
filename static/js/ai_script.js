let isSpeaking = false;

/* ------------------ SPEECH RECOGNITION ------------------ */
const recognition = new (window.SpeechRecognition || window.webkitSpeechRecognition)();
recognition.lang = "en-IN";

function startVoice() {
    stopSpeaking();
    recognition.start();
}

recognition.onresult = function (event) {
    document.getElementById("text").value =
        event.results[0][0].transcript;
};

/* ------------------ HINGLISH DETECTION ------------------ */
function isHinglish(text) {
    const hindiWords = [
        "hai", "kya", "kaise", "kyun", "mera", "tum",
        "paani", "aaj", "kal", "fasal", "khet", "barish",
        "karna", "hoga", "nahi", "haan", "paudhein",
        "mitti", "sichai", "beej", "farming"
    ];

    const words = text.toLowerCase().split(/\s+/);
    let count = 0;
    for (const w of words) {
        if (hindiWords.includes(w)) count++;
    }
    return count >= 2;
}

/* ------------------ CLEAN TEXT FOR SPEECH ------------------ */
function cleanForSpeech(text) {
    return text
        .replace(/\*\*/g, "")
        .replace(/\*/g, "")
        .replace(/_/g, "")
        .replace(/`/g, "")
        .replace(/#+/g, "")
        .replace(/•/g, "")
        .replace(/\s+/g, " ")
        .trim();
}

/* ------------------ ASK AI ------------------ */
async function askAI() {
    stopSpeaking();

    const text = document.getElementById("text").value.trim();
    const replyBox = document.getElementById("reply");



    if (!text) {
        alert("Please enter or speak a question.");
        return;
    }

    replyBox.innerText = "Thinking...";

    try {
        const response = await fetch("/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text })
        });

        const data = await response.json();
        replyBox.innerText = data.reply;
        speak(data.reply);

    } catch (err) {
        replyBox.innerText = "AI service error.";
        console.error(err);
    }
}





/* ------------------ STOP SPEAKING ------------------ */
function stopSpeaking() {
    window.speechSynthesis.cancel();
    isSpeaking = false;
}

/* ------------------ FIND FEMALE VOICE ------------------ */
function findFemaleVoice(langPrefix) {
    const voices = speechSynthesis.getVoices();

    // Prefer Google / Microsoft female voices
    let voice = voices.find(v =>
        v.lang.toLowerCase().startsWith(langPrefix) &&
        /female|google|microsoft|samantha/i.test(v.name)
    );

    if (voice) return voice;

    // Fallback: any voice of that language
    voice = voices.find(v => v.lang.toLowerCase().startsWith(langPrefix));
    if (voice) return voice;

    return voices[0];
}

/* ------------------ SPEAK FUNCTION ------------------ */
function speak(text) {
    if (!window.speechSynthesis) return;

    stopSpeaking();

    const cleanText = cleanForSpeech(text);
    const utterance = new SpeechSynthesisUtterance(cleanText);

    const hasHindiScript = /[\u0900-\u097F]/.test(cleanText);
    const hasEnglish = /[a-zA-Z]/.test(cleanText);
    const hinglish = isHinglish(cleanText);

    // Hindi or Hinglish → Hindi female voice (NO accent)
    if (hasHindiScript || hinglish) {
        utterance.lang = "hi-IN";
        utterance.voice = findFemaleVoice("hi");
    }
    // Pure English → Natural English voice
    else {
        utterance.lang = "en-US";
        utterance.voice = findFemaleVoice("en");
    }

    utterance.rate = 0.95;
    utterance.pitch = 1.05;
    utterance.volume = 1;

    utterance.onstart = () => isSpeaking = true;
    utterance.onend = () => isSpeaking = false;
    utterance.onerror = () => isSpeaking = false;

    speechSynthesis.speak(utterance);
}

/* ------------------ LOAD VOICES ------------------ */
speechSynthesis.onvoiceschanged = () => {
    speechSynthesis.getVoices();
};


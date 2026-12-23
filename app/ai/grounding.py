"""The model can arrange approved explanations. Only our renderer can state facts."""
import re

from pydantic import ValidationError

from app.market_data import canonical
from .schemas import Plan

ALIASES = {
    "wheat": ("wheat", "gehun", "gehu", "gehoon", "गेहूं", "गेहूँ", "गेहुं"),
    "rice": ("rice", "chawal", "चावल"),
    "potato": ("potato", "aloo", "आलू"),
    "onion": ("onion", "pyaz", "pyaaz", "प्याज", "प्याज़"),
    "tomato": ("tomato", "tamatar", "टमाटर"),
    "agra": ("agra", "आगरा"), "ajuha": ("ajuha", "अजुहा"),
    "achalda": ("achalda", "अछल्दा"), "uttar pradesh": ("uttar pradesh", "उत्तर प्रदेश"),
}
CROPS = ("wheat", "rice", "potato", "onion", "tomato")
CURRENT = re.compile(r"\b(today|current|live|aaj|abhi|now(?! transport)|latest live)\b|आज|अभी|वर्तमान", re.I)
UNSUPPORTED = re.compile(
    r"\b(msp|weather|rainfall|scheme[s]?|polic(y|ies)|subsid(y|ies)|yojana|mausam|accuracy|confidence score)\b"
    r"|योजना|नीति|मौसम|बारिश|समर्थन मूल्य|सब्सिडी|एमएसपी", re.I)
SENSITIVE = re.compile(
    r"(?i)\b(?:sk-|gsk_|bearer\s|password\s*[:=]|api[_ -]?key\s*[:=]|eyJ[\w-]+\.)"
    r"|\b[\w.+-]+@[\w.-]+\.\w+|\b\d{10,}\b")


def normal(value):
    value = canonical(value)
    return next((k for k, names in ALIASES.items() if value in names), value)


def mentioned(value, message):
    key = normal(value)
    return any(re.search(r"(?<![\w\u0900-\u097f])" + re.escape(alias) + r"(?![\w\u0900-\u097f])",
                         canonical(message)) for alias in ALIASES.get(key, (key,)))


def language(request, previous):
    if request.language != "auto":
        return request.language
    text = request.message.casefold()
    if "hinglish" in text:
        return "hinglish"
    if "in english" in text or "अंग्रेजी में" in text:
        return "en"
    if re.search(r"[\u0900-\u097f]|hindi", text):
        return "hi"
    if re.search(r"\b(ka|ke|ki|karo|mein|batao|bhav|kya|gehun|pyaz|chawal|aloo|tamatar|dikhao|hai)\b", text):
        return "hinglish"
    return previous if request.conversation_id else "en"


def tr(lang, en, hi, hinglish):
    return {"en": en, "hi": hi, "hinglish": hinglish}[lang]


COPY = {
    "app": ("Choose a crop and exact mandi on Markets. Use historical replay for a past forecast or Decisions to compare proceeds with your own costs.",
            "फसल और सटीक मंडी चुनें। पुराने अनुमान के लिए रिप्ले और अपने खर्चों के साथ तुलना के लिए बिक्री सिम्युलेटर खोलें।",
            "Crop aur exact mandi chunein. Purane forecast ke liye replay aur apne kharch ke saath comparison ke liye simulator kholein."),
    "costs": ("Storage is charged on the original quintals for each 30-day block. Loss reduces saleable quantity. Transport and handling are per lot. Commission applies to gross proceeds. Break-even matches the original net proceeds.",
              "हर 30 दिन का भंडारण मूल मात्रा पर लगता है। नुकसान से बिक्री की मात्रा घटती है। ढुलाई और मजदूरी पूरे लॉट के खर्च हैं। कमीशन सकल राशि पर लगता है। बराबरी का भाव मूल शुद्ध राशि दिलाता है।",
              "Har 30 din ka storage original quantity par lagta hai. Loss se bikne wali quantity ghat ti hai. Transport aur handling per lot hain. Commission gross par hai. Break-even par pehle jitna net milta hai."),
    "forecast": ("The model used data available at the origin. Compare its target estimate with a later observation only when displayed separately.",
                 "मॉडल ने मूल तारीख तक के आँकड़े लिए। लक्ष्य के अनुमान से बाद का वास्तविक भाव तभी मिलाएँ जब वह अलग दिखे।",
                 "Model ne origin tak ka data liya. Target estimate ko baad ke actual se tabhi compare karein jab woh alag dikhaya gaya ho."),
    "unavailable": ("I don’t have a verified source for that request.", "इस जानकारी के लिए मेरे पास प्रमाणित स्रोत नहीं है।", "Iske liye verified source nahi hai."),
    "market": ("Which crop and exact mandi? Include the district, variety and grade if known.",
               "कौन सी फसल और मंडी? ज़िला, किस्म और ग्रेड भी बताएं।", "Kaunsi crop aur mandi? District, variety aur grade bhi batayein."),
    "ambiguous": ("Several markets match. Specify the exact mandi, district, variety and grade.",
                  "कई मिलान मिले। सही मंडी, ज़िला, किस्म और ग्रेड बताएं।", "Kai matches hain. Exact mandi, district, variety aur grade batayein."),
    "date": ("Choose a reported historical date in YYYY-MM-DD and a range of at most 120 days.",
             "दर्ज ऐतिहासिक तारीख YYYY-MM-DD में और अधिकतम 120 दिन की अवधि चुनें।", "Reported date YYYY-MM-DD mein aur maximum 120 din ka range chunein."),
    "horizon": ("Which historical horizon, 30, 60 or 90 days?", "कितने दिन का पुराना अनुमान, 30, 60 या 90?", "Kitne din ka historical forecast, 30, 60 ya 90?"),
    "expenses": ("Provide costs in the simulator or comparison form. For simple cases specify storage per q/month, transport per lot and explicitly confirm zero other costs and loss if applicable.",
                 "सिम्युलेटर या तुलना में खर्च भरें। भंडारण प्रति क्विंटल प्रति माह और ढुलाई प्रति लॉट बताएं। बाकी खर्च और नुकसान शून्य हों तो स्पष्ट करें।",
                 "Simulator ya comparison mein kharch bharein. Storage per q/month, transport per lot dein. Baaki kharch aur loss zero hain toh confirm karein."),
    "quantity": ("How many quintals?", "कितने क्विंटल?", "Kitne quintal?"),
    "missing": ("No verified match for that selection.", "चयन का प्रमाणित रिकॉर्ड नहीं मिला।", "Is selection ka verified record nahi mila."),
    "live_missing": ("No verified observation for today. Try the historical archive.",
                     "आज का प्रमाणित भाव नहीं मिला। पुराने रिकॉर्ड देखें।", "Aaj ka verified bhav nahi mila. Historical archive dekhein."),
    "window": ("This replay needs a compatible historical date and the matching model package. Choose a prepared date in the dashboard.",
               "रिप्ले के लिए सही तारीख और मॉडल पैकेज चाहिए। डैशबोर्ड से उपलब्ध तारीख चुनें।", "Replay ke liye matching date aur model package chahiye. Dashboard ki prepared date chunein."),
    "invalid": ("I couldn’t verify those inputs. Please specify the market, dates and assumptions explicitly.",
                "जानकारी की पुष्टि नहीं हुई। मंडी, तारीख और खर्च साफ़ बताएं।", "Inputs verify nahi hue. Mandi, date aur costs saaf batayein."),
    "tool_error": ("The lookup failed. Please retry later.", "जानकारी नहीं मिली। बाद में प्रयास करें।", "Lookup fail hua. Baad mein retry karein."),
    "limit": ("I stopped repeated or excessive tool requests.", "बार-बार अनुरोध के कारण प्रक्रिया रोक दी।", "Repeated requests rok di gayi hain."),
    "notice": ("For analysis only. No current selling advice.", "केवल विश्लेषण के लिए। यह वर्तमान बिक्री की सलाह नहीं है।", "Sirf analysis ke liye. Yeh live selling advice nahi hai."),
}


def render(lang, content, results):
    invalid = False
    try:
        sections = Plan.model_validate_json(content or "").sections
    except ValidationError:
        invalid = True
        sections = []
    # Always include all evidence and failures, even if the provider omits a result.
    lines = []
    for result in results:
        c = result.card
        if c:
            first = c.fields[0] if c.fields else None
            line = f"{c.title} · {c.identity}"
            if c.observed:
                line += f" · {c.observed}"
            if first:
                line += f" — {first.label} {first.value}"
            lines.append(line)
        if result.status != "ok":
            lines.append(tr(lang, *COPY[result.status]))
    for key in sections:
        if key in ("app", "costs", "forecast") or (not results and key in ("clarify", "unavailable")):
            lines.append(tr(lang, *COPY["market" if key == "clarify" else key]))
    if any(r.card for r in results):
        lines.append(tr(lang, *COPY["notice"]))
    return "\n".join(dict.fromkeys(lines)) or tr(lang, *COPY["unavailable"]), invalid

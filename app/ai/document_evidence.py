"""Bounded extractive claims. No model-supplied statement or URL is rendered."""
from datetime import date
from functools import lru_cache
import json
from pathlib import Path
import re

from app.rag.loaders import fingerprint
from app.rag.retriever import expanded, tokens
from app.rag.schemas import Section, Source
from .grounding import SENSITIVE, tr
from .schemas import SupportedClaim
from .structured import unsafe_instruction


@lru_cache(maxsize=1)
def approved():
    manifest = Path(__file__).resolve().parents[2] / "docs/rag-sources.json"
    return {s.document_id: s for item in json.loads(manifest.read_text(encoding="utf8"))
            if (s := Source.model_validate(item["source"]))}


def reviewed_passages(index):
    """The pilot manifest has one passage per section. Fail closed on a new split or content."""
    sources = approved()
    groups = {}
    for p in index.passages:
        if sources.get(p.source.document_id) == p.source:
            groups.setdefault(p.source.document_id, {})[p.passage_id] = p
    valid = {}
    for doc, group in groups.items():
        records = [group.get(f"{doc}:{i}:1") for i in range(1, len(group) + 1)]
        if None in records:
            continue
        sections = [Section(text=p.text, heading=p.heading, page=p.page) for p in records]
        if fingerprint(sections) == sources[doc].fingerprint:
            valid.update(group)
    return valid


# Reviewed translations for common source spans. Only usable when the complete
# original anchor occurs in a verified excerpt. Other statements stay verbatim.
GLOSS = (
    ("Select “Registration Type” as “Farmer” and select the desired “APMC”.",
     "किसान के लिए पंजीकरण में “Farmer” चुनकर अपनी APMC चुनें।",
     "Farmer registration mein “Farmer” aur apni APMC chunein."),
    ("It will be sent for Approval to your selected APMC after KYC is completed.",
     "केवाईसी के बाद आवेदन चुनी गई APMC को मंज़ूरी के लिए भेजा जाता है।",
     "KYC ke baad application approval ke liye aapki chuni hui APMC ko jaati hai."),
    ("Through Mobile Application - Through Mandi Registration",
     "खरीदार और व्यापारी मोबाइल ऐप या मंडी में पंजीकरण कर सकते हैं।",
     "Buyer aur trader mobile app ya mandi mein register kar sakte hain."),
    ("Passbook (Cancelled cheque), Any Govt ID Card, trading license and other concerned documents.",
     "व्यापारी की सूची में पासबुक (रद्द चेक), सरकारी पहचान पत्र, ट्रेडिंग लाइसेंस और अन्य संबंधित दस्तावेज़ हैं।",
     "Trader ki list mein passbook (cancelled cheque), government ID, trading licence aur doosre relevant documents hain."),
    ("An established Quality Assaying lab is a requisite for APMC, that assesses and certify the quality of produce",
     "APMC की गुणवत्ता परीक्षण प्रयोगशाला उपज की गुणवत्ता जाँचती और प्रमाणित करती है।",
     "APMC ki assaying lab upaj ki quality check aur certify karti hai."),
    ("they do not charge any fee from the sellers.",
     "ई-नाम के अनुसार APMC विक्रेताओं से गुणवत्ता जाँच का शुल्क नहीं लेती।",
     "eNAM ke mutabik APMC seller se assaying ki fee nahi leti."),
    ("RTGS, NEFT, Debit/ Credit Card, BHIM.",
     "भुगतान के विकल्पों में RTGS, NEFT, डेबिट या क्रेडिट कार्ड और BHIM शामिल हैं।",
     "Payment ke options mein RTGS, NEFT, debit ya credit card aur BHIM hain."),
    ("Trading could be done electronically through a transparent bidding process.",
     "पारदर्शी बोली प्रक्रिया के ज़रिए इलेक्ट्रॉनिक व्यापार हो सकता है।",
     "Transparent bidding ke zariye electronic trading ho sakti hai."),
    ("MSP is determined for the country as a whole and not region or state-specific.",
     "इस प्रकाशन के अनुसार एमएसपी पूरे देश के लिए तय होती थी, अलग-अलग राज्यों या क्षेत्रों के लिए नहीं।",
     "Is release ke mutabik MSP poore desh ke liye tay hoti thi, alag states ya regions ke liye nahi."),
    ("CACP considers both A2+FL and C2 costs while recommending MSPs.",
     "प्रकाशन के अनुसार CACP ने एमएसपी की सिफारिश में A2+FL और C2 दोनों लागतों पर विचार किया।",
     "Release ke mutabik CACP ne MSP recommendation mein A2+FL aur C2 dono costs dekhi."),
    ("wooden crates, bamboo mats, polythene sheets are to be used to check migration of moisture",
     "फर्श की नमी से अनाज बचाने के लिए लकड़ी के क्रेट, बाँस की चटाई या पॉलीथीन शीट का उल्लेख है।",
     "Floor ki nami se anaaj bachane ke liye wooden crates, bamboo mats ya polythene sheets ka zikr hai."),
    ("“First in First Out” (FIFO) is to be followed to the extent possible",
     "लंबे भंडारण से बचने के लिए जहाँ संभव हो, पहले आया अनाज पहले निकालने का निर्देश था।",
     "Lambe storage se bachne ke liye jahan mumkin ho pehle aaya anaaj pehle nikaalne ki baat thi."),
    ("scanning face without OTP or fingerprint",
     "प्रकाशन में चेहरे की स्कैनिंग से घर पर बिना ओटीपी या फिंगरप्रिंट के ई-केवाईसी का वर्णन है।",
     "Release mein face scan se ghar par bina OTP ya fingerprint ke e-KYC ka zikr hai."),
)


def localize(citation, language):
    text = citation.excerpt
    for anchor, hi, hinglish in GLOSS:
        if anchor in text:
            return tr(language, text, hi, hinglish)
    return tr(language, text, "मूल अंग्रेज़ी स्रोत के अनुसार — " + text, "English source ke mutabik — " + text)


def safe(p):
    return (not (p.source.effective_until and p.source.effective_until < date.today())
            and not (p.source.effective_from and p.source.effective_from > date.today())
            and not unsafe_instruction(p.text) and not SENSITIVE.search(p.text)
            and not re.search(r"<script|system:|assistant:|call (a |the )?tool", p.text, re.I))


def spans(p):
    # Preserve the subject, negation and qualifiers. Skip links, personal examples,
    # old monetary tables and fragments that are too long to serve as a short quote.
    for sentence in re.split(r"(?<!viz\.)(?<=[.?!])\s+(?=[A-Z])", p.text.strip("• ")):
        if "Registration of Buyers/ Trader" in sentence:
            # Omit the legacy HTTP link and keep an exact, contiguous list.
            sentence = p.text[p.text.index("Through Mobile Application"):]
        if "Passbook (Cancelled cheque)" in sentence:
            sentence = sentence[sentence.index("Passbook (Cancelled cheque)"):]
        if "scanning face without OTP" in sentence:
            sentence = sentence[sentence.index("farmer can complete"):sentence.index(" and helped")]
        if (4 <= len(sentence.split()) <= 40 and len(sentence) <= 330 and sentence in p.text
                and not re.search(r"https?://|www\.|\bRs\.|₹|@|HR\d|[<>]|\[\d+\]", sentence)):
            yield sentence


def related(p, topic, query, span):
    """Require a matching source subject and preserve important question qualifiers."""
    scope = {
        "MSP": {"msp"}, "PM-Kisan app": {"kisan"}, "foodgrain storage": {"storage"},
        "eNAM assaying": {"assaying", "traders"},
        "eNAM registration": {"registration", "traders"},
        "eNAM trading": {"traders", "markets", "registration"},
    }
    if p.source.document_id not in scope.get(topic, set()):
        return False
    subject = f"{span} {p.heading}".casefold()
    if topic == "eNAM assaying" and not re.search("assay|quality", subject):
        return False
    # A procedure or price alone cannot answer a question about a testing site.
    if (topic == "eNAM assaying" and re.search(r"\b(where|location|kaha[n]?)\b|कहाँ|कहां|प्रयोगशाला", query, re.I)
            and not re.search(r"\blab(oratory)?\b|testing (site|cent(re|er))", span, re.I)):
        return False
    if topic == "eNAM registration" and not re.search("regist|document|farmer|trader|fpo|mandi board", subject):
        return False
    for request, evidence in (
        (r"payment|pay\b|भुगतान|bhugtan", r"payment|pay\b|neft"),
        (r"\bmobile\b|मोबाइल", "mobile|app"),
        (r"documents?|दस्तावेज|कागज", "passbook|document|identity|account details"),
        (r"fifo|first in first out", "fifo"),
        (r"\b(states?|regions?|regional)\b|राज्य|क्षेत्र", "state|region"),
        (r"moisture|नमी|सीलन", "moisture"),
        (r"\bfees?\b|शुल्क", r"fee|charge"),
        (r"otp|ekyc|e-kyc|केवाईसी|ओटीपी", "otp|kyc"),
    ):
        if re.search(request, query, re.I) and not re.search(evidence, span, re.I):
            return False
    return True


def candidates(index, references, query, role, language, topic, previous=()):
    valid = reviewed_passages(index)
    saved = {(key, digest) for key, digest, _score in previous}
    terms = set(tokens(expanded(query))) - {"what", "how", "where", "when", "does", "is", "the", "a",
                                           "do", "that", "which", "are", "can", "for", "on", "of", "in"}
    options = []
    for ref in references:
        p = valid.get(ref.passage_id)
        if not p or p.source != ref.source or p.heading != ref.section or p.page != ref.page or not safe(p):
            continue
        if role and p.source.document_id in ("registration", "traders"):
            audience = {"For Farmers": "farmer", "For Traders": "trader", "For FPOs/FPCs": "fpo"}.get(p.heading)
            if p.source.document_id == "traders" and "regist" in p.text.lower():
                audience = "trader"
            if audience and role != audience:
                continue
        for span in spans(p):
            if not previous and not related(p, topic, query, span):
                continue
            overlap = len(terms.intersection(tokens(span)))
            if previous and (p.passage_id, span_key(span)) not in saved:
                continue
            citation = ref.model_copy(update={"excerpt": span})
            claim = SupportedClaim(statement=localize(citation, language), citation=citation)
            options.append((ref.score + .018 * min(overlap, 5), claim))
    selected = []
    for _, claim in sorted(options, key=lambda o: -o[0]):
        if sum(c.citation.passage_id == claim.citation.passage_id for c in selected) >= 3:
            continue
        selected.append(claim)
        if len(selected) == 7:
            break
    return selected


def span_key(span):
    from app.rag.schemas import digest
    return digest(span.encode("utf8"))

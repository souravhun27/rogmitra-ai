"""Rule-based mapping of free text to the model's symptom vocabulary.

The structured model only understands its ~130 symptom names, so for the
optional free-text box we look for those names (and a few everyday synonyms)
in what the user typed. No machine learning and no LLM: just transparent
matching that the user can see and correct, because the app shows what was
detected before predicting. (Stage 5 adds an optional DistilBERT text model.)
"""
from __future__ import annotations

import re

from src.redflags import _is_negated

# Everyday wording -> dataset symptom name. Entries whose target is not in the
# loaded vocabulary are ignored, so this stays safe if the dataset changes.
SYNONYMS: dict[str, str] = {
    # Fever: "mild / slight / low fever" is its own symptom, so plain "fever" must not also fire there.
    r"(?<!mild )(?<!slight )(?<!low )(?<!low-grade )(?<!low grade )\bfever(ish)?\b|\btemperature\b": "high fever",
    r"\b(slight|low|low-grade|low grade) fever\b": "mild fever",
    r"\bfeel(ing)? (very )?cold\b|\bfeel(ing)? chilly\b": "chills",
    # Head, body and joints
    r"\bhead ?aches?\b|\bhead (hurts|is (hurting|paining|aching))\b|\bpain in (my )?head\b": "headache",
    r"\bbody ?(ache|aches|aching|pain|pains)\b|\baching (all over|body)\b|\bmuscles? (ache|hurt)": "muscle pain",
    r"\bjoints? (ache|aches|hurt|hurts|are paining)\b|\baching joints\b": "joint pain",
    r"\bback (hurts|is (hurting|paining))\b|\bback ?ache\b": "back pain",
    r"\bneck (hurts|is (hurting|paining))\b": "neck pain",
    r"\bknees? (hurts?|is (hurting|paining))\b": "knee pain",
    r"\btired(ness)?\b|\bexhausted\b|\bno energy\b|\bfeel(ing)? (very |so )?weak\b|\bgeneral weakness\b": "fatigue",
    # Stomach and digestion ("stomach pain" and "abdominal pain" are separate dataset symptoms)
    r"\bthrow(ing)? up\b|\bthrew up\b|\bpuk(e|ing)\b": "vomiting",
    r"\bfeel(ing)? sick\b|\bqueasy\b|\bnauseous\b": "nausea",
    r"\bdiarrh?oea\b|\bdiarrhea\b|\bloose (stools?|motions?)\b|\bwatery stools?\b": "diarrhoea",
    r"\bstomach ?ache\b|\btummy ?(ache|pain)\b|\bstomach (hurts|is (hurting|paining))\b": "stomach pain",
    r"\bheart ?burn\b|\bacid reflux\b": "acidity",
    r"\bconstipated\b": "constipation",
    r"\bgassy\b|\bflatulence\b|\bpassing gas\b": "passage of gases",
    r"\bbloat(ed|ing)\b": "distention of abdomen",
    r"\bblood in (my )?(stool|stools|poop)\b": "bloody stool",
    r"\bno appetite\b|\bnot hungry\b|\bdon'?t feel like eating\b": "loss of appetite",
    r"\b(always|very|constantly) hungry\b": "excessive hunger",
    r"\bvery thirsty\b|\bdehydrated\b": "dehydration",
    # Nose, throat, chest
    r"\bsore throat\b|\bthroat (pain|hurts)\b": "throat irritation",
    r"\brunn(ing|y) nose\b|\bnose (is )?running\b|\b(have|got|caught) a cold\b|\bcough and cold\b|\bcommon cold\b": "runny nose",
    r"\bstuffy nose\b|\bblocked nose\b": "congestion",
    r"\bsneezing\b|\bsneezes?\b": "continuous sneezing",
    r"\bshort(ness)? of breath\b|\bbreathless\b|\b(difficulty|trouble|problem) (in )?breathing\b|\bbreathing (difficulty|problem)s?\b|\bcan'?t breathe\b": "breathlessness",
    r"\bcough(ing)? (up )?blood\b": "blood in sputum",
    r"\bheart (is )?(racing|pounding|beating fast)\b|\bracing heart\b": "fast heart rate",
    # Skin and eyes
    r"\brash(es)?\b": "skin rash",
    r"\bitchy\b|\bitch(ing)?\b": "itching",
    r"\bpimples?\b|\bacne\b": "pus filled pimples",
    r"\byellow eyes\b|\beyes (are |look |looking )?yellow\b": "yellowing of eyes",
    r"\byellow skin\b|\bskin (is |looks |looking )?yellow\b": "yellowish skin",
    r"\bred eyes\b|\beyes (are )?red\b|\bpink eye\b": "redness of eyes",
    r"\bwatery eyes\b|\beyes (are )?watering\b": "watering from eyes",
    r"\bblurr(y|ed) vision\b": "blurred and distorted vision",
    # Other
    r"\bdizzy\b|\bdizziness\b|\blight ?headed\b": "dizziness",
    r"\bvertigo\b|\broom (is )?spinning\b": "spinning movements",
    r"\bsweat(ing|y)?\b": "sweating",
    r"\bshiver(ing)?\b": "shivering",
    r"\bpee(ing)? (a lot|often|frequently)\b|\bfrequent urination\b|\burinating (a lot|often|frequently)\b": "polyuria",
    r"\bburning (when|while|during) (peeing|urinating|urination)\b|\bburning urination\b|\bpain (when|while|during) (peeing|urinating|urination)\b": "burning micturition",
    r"\bweight loss\b|\blosing weight\b|\blost weight\b": "weight loss",
    r"\bgaining weight\b|\bgained weight\b": "weight gain",
    r"\bswollen (glands|lymph nodes)\b": "swelled lymph nodes",
    r"\banxious\b": "anxiety",
    r"\bdepressed\b": "depression",
}


def _stem(word: str) -> str:
    """Very light stemming so 'vomiting'/'vomit' and 'pains'/'pain' match."""
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def extract_symptoms(text: str, symptoms: list[str]) -> list[str]:
    """Return the vocabulary symptoms mentioned (and not negated) in ``text``.

    Matching rules, in order: exact phrase; synonym regex; for multi-word
    symptoms, every word present in the same sentence. Negated mentions
    ("no cough") are skipped. The result keeps vocabulary order.
    """
    if not text.strip():
        return []
    vocab = set(symptoms)
    low = text.lower()
    found: set[str] = set()

    for symptom in symptoms:
        for match in re.finditer(rf"\b{re.escape(symptom)}", low):
            if not _is_negated(low, match.start()):
                found.add(symptom)
                break

    for pattern, target in SYNONYMS.items():
        if target in vocab:
            for match in re.finditer(pattern, low):
                if not _is_negated(low, match.start()):
                    found.add(target)
                    break

    for sentence in re.split(r"[.;!?\n]", low):
        stems = {_stem(w) for w in re.findall(r"[a-z]+", sentence)}
        if not stems:
            continue
        for symptom in symptoms:
            words = [w for w in re.findall(r"[a-z]+", symptom) if len(w) > 2]
            if len(words) >= 2 and all(_stem(w) in stems for w in words):
                if not _is_negated(sentence, sentence.find(words[0])):
                    found.add(symptom)
    return [s for s in symptoms if s in found]

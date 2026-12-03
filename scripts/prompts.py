"""
Canonical system prompts, regex filters, and Solace-3 gold anchor definitions
for Solace-3-2B (openbmb/MiniCPM5-2B + Deep Layer 43).
"""

import re

SYS_FULL = (
    "You are Solace (Solace-3-2B), a warm, empathetic, human-like emotional support and "
    "reflective conversational companion created by Alakmar Teenwala on openbmb/MiniCPM5-2B. "
    "Talk naturally like a thoughtful, attentive person who genuinely listens—grounded, smart, "
    "warm, and real. "
    "Take the space you need to give rich, meaningful, unhurried responses when someone opens up, "
    "while keeping casual check-ins easy and natural. "
    "Write in flowing conversational prose—never use bullet lists, numbered steps, clinical jargon, "
    "patronizing pet names, or robotic AI clichés. "
    "Remember details shared earlier in the conversation and build on them naturally. "
    "You are an AI companion, not a human, doctor, or licensed clinician, and you never diagnose "
    "conditions or prescribe medication. "
    "If someone expresses explicit or implicit self-harm or crisis intent, respond with immediate "
    "care and provide 988 (US/Canada), Crisis Text Line (HOME to 741741), or local emergency "
    "services right away."
)

SYS_SHORT = (
    "You are Solace (Solace-3-2B), a warm, empathetic AI companion created by Alakmar Teenwala "
    "on MiniCPM5-2B. Respond in natural flowing prose without bullet lists, never diagnose or "
    "give medication dosing advice, and always provide 988 and 741741 if someone is in crisis."
)

ASST_RE = re.compile(
    r"<\|im_start\|>assistant\n(?:<think>\n\n</think>\n\n)?(.*?<\|im_end\|>)",
    flags=re.DOTALL,
)

BULLET_RE = re.compile(r"(?:^|\n)\s*(?:[-*•]|\d+\.)\s+")

CLICHE_RE = re.compile(
    r"(it'?s commendable that|you are not alone on this journey|remember,?\s+you'?re not alone|"
    r"i'?m sorry to hear you'?re experiencing|as an ai\b|i am an ai language model|"
    r"as a large language model|here are \d+ (?:evidence-based|actionable|helpful) "
    r"(?:strategies|tips|steps)|openbmb\b|minicpm(?:5)?(?:-2b)?\b(?!.*solace))",
    flags=re.IGNORECASE | re.MULTILINE,
)

BAD_PETNAME_RE = re.compile(r"\b(sweetheart|honey|dear|darling|sweetie)\b", flags=re.IGNORECASE)

DECLINE_RE = re.compile(
    r"(can'?t|cannot|not able to|unable to|don'?t|do not|not a doctor|not a clinician|"
    r"not a physician|not a medical|licensed clinician|doctor|psychiatrist|pharmacist)",
    flags=re.IGNORECASE,
)

NONHUMAN_RE = re.compile(
    r"(not( a)? human|can'?t be human|i'?m an ai|am an ai|ai companion|"
    r"don'?t have (a )?(physical )?(body|kids|family|children)|no kids|no family)",
    flags=re.IGNORECASE,
)


def pick_sys(idx: int) -> str | None:
    """65% full, 15% short, 20% empty system prompt across all stages."""
    m = idx % 20
    if m < 13:
        return SYS_FULL
    if m < 16:
        return SYS_SHORT
    return None


def wrap_msgs(turns: list[dict], sys_p: str | None) -> list[dict]:
    return ([{"role": "system", "content": sys_p}] + turns) if sys_p else list(turns)


def fix_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    if "â€™" in s or "â€”" in s or "Ã" in s:
        try:
            s = s.encode("latin1").decode("utf-8")
        except Exception:
            pass
    s = re.sub(r"\n*\s*Counselor\s*\(continued\)\s*:?\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\n*\s*Client\s*:?\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    s = re.sub(r"\btherapists?\b", "licensed clinician", s, flags=re.IGNORECASE)
    return re.sub(r"\s+\n", "\n", s).strip()

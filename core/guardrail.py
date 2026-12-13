"""Cybersecurity topic guardrail shared by the chat endpoints.

The desktop app must refuse non-cybersecurity topics with a deterministic
keyword gate (not just the persona prompt), and retry once when a model
wrongly refuses an on-topic security question.
"""
import re
from typing import Tuple

CYBERSECURITY_KEYWORDS = [
    r"\b(security|cyber(?:security)?|infosec|application\s*security|appsec)s?\b",
    r"\b(vulnerab(?:ility|le)|exploit|att(?:ack|&?ck)|threat|malware|ransomware|phishing)s?\b",
    r"\b(risk|compliance|audit|governance|policy|incident|breach|compromise)s?\b",
    r"\b(nist|owasp|mitre|cis|iso\s*(?:/iec\s*)?27001|soc\s*2|pci[\s-]*dss|gdpr|hipaa|cobit|cmmc)\b",
    r"\b(cve|cwe|capec)[\s-]?\d*\b",
    r"\b(firewall|ids|ips|siem|soc|encryption|encrypted|authentication|authorization)s?\b",
    r"\b(access\s*control|iam|identity|privilege|zero\s*trust|vpn|tls|ssl)s?\b",
    r"\b(patch(?:es)?|hardening|configuration|misconfiguration|baseline)s?\b",
    r"\b(logs?|monitoring|detection|detect|respond|recovery|recover|protect|identify)\b",
    r"\b(sql|sqli|injection|xss|csrf|ssrf|deserializ|payload|webshell|privilege\s*escap)\b",
    r"\b(iv|traversal|directory\s*traversal|code\s*injection|command\s*injection)\b",
    r"\b(reverse\s*shell|shell|buffer\s*overflow|malicious|trojan|rootkit|botnet)s?\b",
    r"\b(reports?|findings?|remediat\w*|recommendations?|executive\s*summary|risk\s*rating)\b",
    r"\b(upload|document|config|code\s*review|architecture|network\s*diagram)s?\b",
    r"\b(secur(?:e|ity)|harden|encrypt|protect)s?\b",
]

OFF_TOPIC_RESPONSE = (
    "I'm Fortis, a cybersecurity advisory assistant. I can only help with "
    "security-related topics such as:\n\n"
    "- Document, configuration, and code security reviews\n"
    "- Framework mapping (NIST CSF, OWASP Top 10, CIS Controls)\n"
    "- Risk assessment and remediation advice\n"
    "- Security report generation\n\n"
    "Please ask a cybersecurity question or upload a document for review."
)

_REFUSAL_MARKERS = (
    "i can only help with security-related topics",
    "please ask a cybersecurity question",
)

_COMPILED = [re.compile(p, re.IGNORECASE) for p in CYBERSECURITY_KEYWORDS]

# Action + artifact pairing: the app's own ingest copy says "Ask me to review
# it", so review/analyse requests about an attached artifact must pass the
# gate even when no single keyword family matches ("Review the attached
# code" matched nothing: "code" alone and "review" alone are not keywords).
_ACTION_RE = re.compile(
    r"\b(review|analy[sz]e|assess|audit|examine|inspect|check|explain|"
    r"walk\s*through|look\s+(?:at|over|into))\b",
    re.IGNORECASE,
)
_ARTIFACT_RE = re.compile(
    r"\b(code|source(?:\s*code|\s*file)?|script|repo(?:sitory)?|codebase|file|"
    r"snippet|attachment|attached|config|policy|document|log)s?\b",
    re.IGNORECASE,
)

# Non-Latin scripts: the keyword list is English-only, so a Chinese or Arabic
# security question would false-refuse. Let those through and rely on the
# persona prompt (which understands the topic) instead of a keyword miss.
_NON_LATIN_SCRIPT_RE = re.compile(r"[\u0600-\u06FF\u3000-\u9FFF\uFF00-\uFFEF]")


def is_cybersecurity_related(text: str) -> bool:
    t = (text or "").lower()
    if _NON_LATIN_SCRIPT_RE.search(t):
        return True
    if any(p.search(t) for p in _COMPILED):
        return True
    return bool(_ACTION_RE.search(t) and _ARTIFACT_RE.search(t))


def is_offtopic_refusal(reply: str) -> bool:
    lowered = (reply or "").lower()
    return any(m in lowered for m in _REFUSAL_MARKERS)


# Openings a (wrong) model refusal starts with. While a streamed reply could
# still be one of these, the chat stream holds output back so a refusal that
# triggers the forced retry is never shown to the user; any other opening is
# streamed immediately.
_REFUSAL_OPENERS = (
    "i'm fortis", "i am fortis", "as fortis", "fortis is", "sorry", "i'm sorry",
    "i am sorry", "i can only", "i can't", "i cannot", "unfortunately",
)
REFUSAL_HOLD_CHARS = 240


def may_be_refusal_opening(text: str) -> bool:
    """True while `text` (a reply prefix) is still compatible with a refusal
    opening, so a streaming caller should keep buffering."""
    head = " ".join((text or "").split()).lower().lstrip("*_#> ")
    if not head:
        return True
    return any(o.startswith(head) or head.startswith(o) for o in _REFUSAL_OPENERS)


def forced_answer_prompt(original_request: str) -> str:
    """Retry instruction appended when the model wrongly refuses an on-topic
    security question."""
    return (
        "This is a cybersecurity topic. Answer the user's question directly "
        "and completely. Do not refuse. Original request: " + (original_request or "")
    )


def classify(message: str) -> Tuple[str, str]:
    """Returns (kind, reply): 'ok' when the message is in scope; 'offtopic'
    plus the refusal text otherwise."""
    if is_cybersecurity_related(message):
        return "ok", ""
    return "offtopic", OFF_TOPIC_RESPONSE

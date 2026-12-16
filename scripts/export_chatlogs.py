import json, re, sys
from pathlib import Path
OUT = Path.home()/"Desktop/Projects/ona-turndesk/chatlogs"
RED = [
 (re.compile(r"hf_[A-Za-z0-9]{8,}"), "[REDACTED_TOKEN]"),
 (re.compile(r"(sk|ak|pk|rk)-[A-Za-z0-9_\-]{12,}"), "[REDACTED_KEY]"),
 (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
 (re.compile(r"\b\d{1,3}(\.\d{1,3}){3}\b"), "[ip]"),
 (re.compile(r"[\w-]+\.ts\.net"), "[tailnet-host]"),
 (re.compile(r"Lluis|Lluís", re.I), "[family member]"),
 (re.compile(r"(api[-_ ]?key|password|secret)[^\n]{0,80}", re.I), r"\1 [REDACTED]"),
 (re.compile(r"/Users/eduardfausgil"), "~"),
 (re.compile(r"<t3_code_instructions>(?:(?!\n## \[).)*?(?:</t3_code_instructions>|(?=\n## \[)|\Z)", re.S), "[harness instructions omitted]"),
 (re.compile(r"<system-reminder>.*?</system-reminder>", re.S), ""),
]
def scrub(t):
    for r, s in RED: t = r.sub(s, t)
    return t
# 1) Ona research thread archive (already user/assistant only)
src = Path.home()/".t3faus/scratch/2026-11-18-can-you-look-for-how-731dfbac/docs/THREAD_ARCHIVE.md"
(OUT/"02_ona_model_research_thread_nov2026.md").write_text(scrub(src.read_text()))
# 2) This session (Claude Code jsonl) user + assistant text
j = Path(sys.argv[1]); lines = []
for raw in j.read_text().splitlines():
    try: e = json.loads(raw)
    except: continue
    m = e.get("message") or {}
    role = m.get("role") or e.get("type")
    c = m.get("content")
    texts = []
    if isinstance(c, str): texts = [c]
    elif isinstance(c, list):
        for b in c:
            if isinstance(b, dict) and b.get("type") == "text": texts.append(b["text"])
            if isinstance(b, dict) and b.get("type") == "tool_use":
                inp = b.get("input", {}); d = inp.get("description") or inp.get("title") or ""
                if d: texts.append(f"_(tool: {b.get('name')} — {d})_")
    t = "\n".join(x for x in texts if x.strip())
    if role in ("user","assistant") and t.strip() and "tool_result" not in str(c)[:40]:
        lines.append(f"### {role.upper()}\n\n{scrub(t).strip()}\n")
(OUT/"01_build_session_claude_code_dec15.md").write_text("# Build session: Ona TurnDesk (Claude Code, Dec 15 2026)\n\nUser prompts and assistant replies from the session that built this prototype. Tool outputs are omitted; tool calls are listed by their one-line description. Secrets, emails, IPs and private names are redacted.\n\n" + "\n".join(lines))
print("ok", len(lines))

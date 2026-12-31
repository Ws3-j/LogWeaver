# semantic/template_parser.py
import re
from semantic.llm_client import chat

_NOISE_WORDS = {
    "the", "a", "an", "to", "of", "on", "in", "for", "with", "from",
    "and", "or", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "as", "at", "by",
}


def _clean_word(word: str):
    if not word:
        return None
    word = word.strip().strip('"\'`.,;:!?()[]{}<>').strip()
    parts = [p for p in word.split() if p.lower() not in _NOISE_WORDS]
    return parts[0] if parts else None


def _build_single_prompt(template_text: str) -> str:
    return f"""You are a log semantics extractor. For the given log template, identify exactly:
1. One core ACTION verb (what the system did)
2. One core STATE noun (the object/status being acted upon)

Rules:
- Output ONLY two lines in this exact format:
Action: <action_word>
State: <state_word>
- Use single lowercase English words only.
- Do NOT explain, do NOT add examples, do NOT add markdown.

Examples:
Template: Receiving block [ID] src: [*] dest: /[IPANDPORT]
Action: receive
State: block

Template: PacketResponder [NUM] for block [ID] terminating
Action: terminate
State: responder

Template: {template_text}
Action:"""


def _build_batch_prompt(templates: dict) -> str:
    lines = [
        "You are a log semantics extractor. For each log template below, identify exactly one core ACTION verb and one core STATE noun.",
        "",
        "Output format for each template:",
    ]
    for idx in templates:
        lines.append(f"{idx} Action: <action_word>")
        lines.append(f"{idx} State: <state_word>")
    lines.append("")
    lines.append("Rules:")
    lines.append("- Use single lowercase English words only.")
    lines.append("- Do NOT explain, do NOT add examples, do NOT add markdown.")
    lines.append("")
    lines.append("Templates:")
    for idx, text in templates.items():
        lines.append(f"{idx}: {text}")
    lines.append("")
    return "\n".join(lines)


def _parse_action_state_lines(raw: str) -> dict:
    results = {}
    for line in raw.splitlines():
        line = line.strip()
        m = re.match(r"^(T\d+)\s+[Aa]ction:\s*(.+)$", line)
        if m:
            idx, val = m.group(1), _clean_word(m.group(2))
            results.setdefault(idx, {})["action"] = val
            continue
        m = re.match(r"^(T\d+)\s+[Ss]tate:\s*(.+)$", line)
        if m:
            idx, val = m.group(1), _clean_word(m.group(2))
            results.setdefault(idx, {})["state"] = val
    return results


def parse_template(template_text: str) -> dict:
    if not template_text or not isinstance(template_text, str):
        return {"action": None, "state": None}
    try:
        raw = chat(_build_single_prompt(template_text), temperature=0.0, max_tokens=256)
    except Exception as e:
        print(f"[parse_template] LLM call failed: {e}")
        return {"action": None, "state": None}
    if not raw:
        return {"action": None, "state": None}
    res = _parse_action_state_lines(
        "\n".join([f"T1 {line}" for line in raw.splitlines()])
    ).get("T1", {})
    return {"action": res.get("action"), "state": res.get("state")}


def parse_templates_batch(templates: dict) -> dict:
    if not templates:
        return {}
    items = list(templates.items())
    all_results = {}

    for i in range(0, len(items), 10):
        batch_items = items[i:i + 10]
        idx_map = {f"T{j+1}": tid for j, (tid, _) in enumerate(batch_items)}
        batch_texts = {f"T{j+1}": text for j, (_, text) in enumerate(batch_items)}

        try:
            raw = chat(_build_batch_prompt(batch_texts), temperature=0.0, max_tokens=256)
        except Exception as e:
            print(f"[parse_templates_batch] batch {i}-{i+len(batch_items)} failed: {e}")
            for tid, text in batch_items:
                try:
                    all_results[tid] = parse_template(text)
                except Exception:
                    all_results[tid] = {"action": None, "state": None}
            continue

        parsed = _parse_action_state_lines(raw) if raw else {}
        for idx, tid in idx_map.items():
            res = parsed.get(idx, {})
            all_results[tid] = {"action": res.get("action"), "state": res.get("state")}

    return all_results

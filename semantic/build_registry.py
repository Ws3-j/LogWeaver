"""Build {dataset}.registry.json from templates using DeepSeek API."""
import json
import os
import time
from .template_parser import parse_template


def _key(template_id):
    return "ID=" + str(template_id)


def _template_text(item):
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return item.get("template", item.get("text", ""))
    return ""


def build_registry(templates, out_path, resume=True, delay=0.2):
    """Build registry from {tid: template_text} mapping.
    Args:
        templates: dict[int, str] or dict[int, dict]
        out_path: path to write registry json
        resume: skip already processed template ids
        delay: seconds between API calls
    """
    if resume and os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            registry = json.load(f)
    else:
        registry = {}

    total = len(templates)
    for i, (tid, item) in enumerate(templates.items(), 1):
        key = _key(tid)
        if key in registry:
            continue
        text = _template_text(item)
        if not text:
            registry[key] = {"action": None, "state": None}
            continue
        try:
            parsed = parse_template(text)
        except Exception as e:
            print("Failed to parse template %s: %s" % (tid, e))
            parsed = {"action": None, "state": None}
        registry[key] = parsed
        print("[%s/%s] %s -> %s" % (i, total, key, parsed))
        time.sleep(delay)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)


def load_registry(path):
    """Load registry json."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

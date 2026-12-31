"""Load template annotations and LLM-extracted action/state words."""
import json
import os
import numpy as np

from config.paths import PROJECT_ROOT, DATASET_ROOT, GLOVE_PATH


class LogWeaverLoader:
    """Load registry ``{tid: {"action", "state"}}`` and GloVe vectors."""

    def __init__(self, dataset_name, project_root=PROJECT_ROOT,
                 glove_path=None, dim=300):
        self.dataset_name = dataset_name
        self.project_root = project_root
        self.dim = dim
        self.glove_path = glove_path or GLOVE_PATH
        # 旧 bootstrap JSON 已废弃，改为可选
        self.json_path = os.path.join(project_root, f"{dataset_name}.json")
        # 新 registry 统一放在 dataset/ 目录下
        self.registry_path = os.path.join(
            DATASET_ROOT, f"{dataset_name}.registry.json")
        self.templates = {}      # tid -> legacy annotation (optional)
        self.registry = {}       # tid -> {"action": str, "state": str}
        self.word2vec = {}
        self.load_json()         # optional
        self.load_registry()
        self.load_glove()

    def _parse_template_id(self, key: str) -> int:
        """兼容旧格式 'ID=1' 和新格式 '1'。"""
        key = str(key).strip()
        if "=" in key:
            return int(key.split("=")[-1])
        return int(key)

    def load_json(self):
        if not os.path.exists(self.json_path):
            print("Note: legacy template JSON not found at %s (optional)" % self.json_path)
            return
        with open(self.json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for key, value in data.items():
            template_id = self._parse_template_id(key)
            self.templates[template_id] = value
        print("Loaded %s templates from %s.json" % (
            len(self.templates), self.dataset_name))

    def load_registry(self):
        if not os.path.exists(self.registry_path):
            print("Warning: registry not found at %s" % self.registry_path)
            return
        with open(self.registry_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for key, value in data.items():
            template_id = self._parse_template_id(key)
            self.registry[template_id] = value
        print("Loaded %s registry entries from %s" % (
            len(self.registry), self.registry_path))

    def load_glove(self):
        if not os.path.exists(self.glove_path):
            print("Warning: glove not found at %s" % self.glove_path)
            return
        with open(self.glove_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != self.dim + 1:
                    continue
                word = parts[0]
                vec = np.array(parts[1:], dtype=np.float32)
                self.word2vec[word] = vec
        print("Loaded %s glove vectors" % len(self.word2vec))

    def get_action(self, template_id):
        if template_id in self.registry:
            return self.registry[template_id].get("action") or ""
        return ""

    def get_state(self, template_id):
        if template_id in self.registry:
            return self.registry[template_id].get("state") or ""
        return ""

    def vectorize_word(self, word):
        if not word:
            return np.zeros(self.dim, dtype=np.float32)
        word = word.lower().strip()
        vec = self.word2vec.get(word)
        if vec is None:
            return np.zeros(self.dim, dtype=np.float32)
        return vec

    def get_action_vec(self, template_id):
        return self.vectorize_word(self.get_action(template_id))

    def get_state_vec(self, template_id):
        return self.vectorize_word(self.get_state(template_id))


if __name__ == "__main__":
    loader = LogWeaverLoader("HDFS")
    for tid in list(loader.registry.keys())[:5]:
        print("ID=%s action=%s state=%s" % (
            tid, loader.get_action(tid), loader.get_state(tid)))

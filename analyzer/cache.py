"""Per-lesson cache folder helpers. A stage is skipped when its output already exists."""
import json
from pathlib import Path


class LessonCache:
    def __init__(self, root, lesson_id):
        self.dir = Path(root) / lesson_id
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, name):
        return self.dir / name

    def has(self, *names):
        return all(self.path(n).exists() for n in names)

    def load(self, name):
        with open(self.path(name)) as f:
            return json.load(f)

    def save(self, name, data):
        tmp = self.path(name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        tmp.replace(self.path(name))  # atomic, so a crash never leaves a half-written stage


def log(stage, msg):
    print(f"[{stage}] {msg}", flush=True)

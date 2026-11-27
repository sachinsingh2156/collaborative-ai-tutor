"""Shared knowledge & memory layer: course data, RAG retriever, semantic cache, deterministic grader."""
import json, re, pathlib
import numpy as np
from . import llm

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"


class Course:
    def __init__(self):
        d = json.loads((DATA / "course.json").read_text())
        self.concepts = {c["id"]: c for c in d["concepts"]}
        self.order = [c["id"] for c in d["concepts"]]
        self.questions = {q["id"]: q for q in d["questions"]}
        self.chunks = [(c["id"], n) for c in d["concepts"] for n in c["notes"]]

    def concept_menu(self):
        return "\n".join(f"- {cid}: {c['name']} (prerequisites: {', '.join(c['prereqs']) or 'none'})"
                         for cid, c in self.concepts.items())


class Retriever:
    """Dense retrieval over course notes with nomic-embed-text. Index built once offline."""
    def __init__(self, course):
        self.course = course
        self.mat = np.array(llm.embed([f"search_document: {t}" for _, t in course.chunks]))
        self.mat /= np.linalg.norm(self.mat, axis=1, keepdims=True)

    def query_vec(self, text, ledger):
        v = np.array(llm.embed(f"search_query: {text}", ledger)[0])
        return v / np.linalg.norm(v)

    def top(self, qv, k=3):
        idx = np.argsort(-(self.mat @ qv))[:k]
        return [self.course.chunks[i] for i in idx]

    @staticmethod
    def format(chunks):
        return "\n".join(f"[{c}] {t}" for c, t in chunks)


class SemanticCache:
    """Reuses answers to near-duplicate non-personalised requests (explain/doubt)."""
    def __init__(self, threshold=0.90):
        self.threshold, self.items = threshold, []

    def get(self, qv, intent, concept):
        best, sim = None, -1
        for v, i, c, resp, src in self.items:
            if i == intent and c == concept:
                s = float(v @ qv)
                if s > sim:
                    best, sim = (resp, src), s
        if best and sim >= self.threshold:
            return best[0], best[1], sim
        return None, None, sim

    def put(self, qv, intent, concept, resp, src):
        self.items.append((qv, intent, concept, resp, src))


_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def grade_auto(q, student_answer):
    """Deterministic grading for numeric / MCQ items. Returns (correct, misconception or None)."""
    sa = student_answer.strip()
    if q["type"] == "num":
        nums = _NUM.findall(sa)
        val = nums[-1] if nums else None
        ok = val is not None and abs(float(val) - float(q["answer"])) < 1e-6
        mc = None
        if not ok and val is not None:
            mc = next((m for m, w in q["distractors"].items() if abs(float(w) - float(val)) < 1e-6), None)
        return ok, mc
    m = re.findall(r"\b([A-D])\b", sa.upper())
    letter = m[-1] if m else None
    ok = letter == q["answer"]
    mc = None if ok else next((k for k, w in q["distractors"].items() if w == letter), None)
    return ok, mc

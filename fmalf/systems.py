"""The tutoring systems under comparison: single-LLM tutors, conventional MAS, F-MALF and its ablations."""
import re
import time
from . import llm, agents as A
from .knowledge import Course, Retriever, SemanticCache, grade_auto
from .router import Router
from .bkt import BKT

LARGE, SMALL, TINY = "qwen3:30b-a3b", "qwen2.5:3b", "qwen2.5:1.5b"


class Shared:
    """Built once: course data and the offline RAG index (index cost is a one-off, reported separately)."""
    def __init__(self):
        self.course = Course()
        t0 = time.perf_counter()
        self.retriever = Retriever(self.course)
        self.index_build_s = time.perf_counter() - t0


class System:
    name = "base"
    models = []

    def __init__(self, shared):
        self.S, self.course, self.ret = shared, shared.course, shared.retriever

    def serve(self, turn):
        L = llm.Ledger()
        t0 = time.perf_counter()
        out = self._serve(turn, L)
        out.update(L.summary())
        out["latency_s"] = time.perf_counter() - t0
        out["system"], out["turn_id"] = self.name, turn["id"]
        return out

    def _notes(self, text, L, k=3):
        qv = self.ret.query_vec(text, L)
        return qv, self.ret.format(self.ret.top(qv, k))


class SingleTutor(System):
    """Baseline 1: one LLM does every educational task in a single call (with the same RAG context)."""
    def __init__(self, shared, model, name):
        super().__init__(shared)
        self.model, self.name, self.models = model, name, [model, "nomic-embed-text"]

    def _serve(self, turn, L):
        _, notes = self._notes(turn["text"], L)
        resp = llm.chat(self.model, A.SINGLE, A.user_msg(self.course, turn, notes), L, agent="tutor")
        return {"response": resp, "route": "single"}


class ConventionalMAS(System):
    """Baseline 2: LLM coordinator + every specialist on every turn + LLM synthesiser (all one model)."""
    def __init__(self, shared, model=LARGE, name="B2-MAS-L"):
        super().__init__(shared)
        self.model, self.name, self.models = model, name, [model, "nomic-embed-text"]

    def _serve(self, turn, L):
        m = self.model
        _, notes = self._notes(turn["text"], L)
        base = A.user_msg(self.course, turn, notes)
        plan = llm.chat(m, A.COORDINATOR, base, L, agent="coordinator", max_tokens=120)
        u = f"{base}\n\nCoordinator instructions: {plan}"
        outs = {
            "Teacher": llm.chat(m, A.TEACHER, u, L, agent="teacher"),
            "Doubt-Solver": llm.chat(m, A.DOUBT, u, L, agent="doubt"),
            "Assessment": llm.chat(m, A.ASSESS_GRADE if turn.get("qid") else A.ASSESS_GEN, u, L, agent="assessment"),
            "Mentor": llm.chat(m, A.MENTOR, u if turn.get("history") else u + "\n(No assessment history yet; "
                               "suggest a sensible next step.)", L, agent="mentor"),
        }
        merged = "\n\n".join(f"### {k}\n{v}" for k, v in outs.items())
        resp = llm.chat(m, A.SYNTH, f"{base}\n\nSpecialist outputs:\n{merged}", L, agent="synthesiser", max_tokens=400)
        return {"response": resp, "route": "all"}


class FMALF(System):
    """Proposed: zero-LLM router, selective activation, heterogeneous models, BKT mentor, RAG, semantic cache.

    Flags turn individual frugal mechanisms off for ablations.
    """
    def __init__(self, shared, name="F-MALF", cache=True, rag=True, selective=True, heterogeneous=True,
                 cache_threshold=0.90, synth_cap=True, collab=None):
        super().__init__(shared)
        self.synth_cap = synth_cap  # round 2 (2A): False = synthesiser without the 180-word limit
        self.collab = collab        # round 2 (3A/3C): None | "verify" | "escalate" (explain/doubt only)
        self.name, self.use_rag, self.selective, self.het = name, rag, selective, heterogeneous
        self.cache = SemanticCache(cache_threshold) if cache else None
        self.teacher_m = SMALL
        self.assess_m = TINY if heterogeneous else SMALL
        self.models = sorted({SMALL, self.assess_m, "nomic-embed-text"} | ({LARGE} if collab == "escalate" else set()))
        self.served_q = set()
        self.router = Router(self.course, self.ret)

    # --- specialist agents -------------------------------------------------
    def teacher(self, turn, notes, L, model=None):
        return llm.chat(model or self.teacher_m, A.TEACHER, A.ctx_notes(notes) + "\nStudent: " + turn["text"], L,
                        agent="teacher" if model is None else "teacher-escalated")

    def doubt(self, turn, concept, notes, L, model=None):
        mcs = self.course.concepts[concept]["misconceptions"].values() if concept else []
        known = "\nKnown misconceptions for this topic:\n" + "\n".join(f"- {m}" for m in mcs) if mcs else ""
        return llm.chat(model or self.teacher_m, A.DOUBT + known, A.ctx_notes(notes) + "\nStudent: " + turn["text"], L,
                        agent="doubt" if model is None else "doubt-escalated")

    def verify(self, turn, notes, draft, L):
        """Round 2: one sequential check of a single draft. Returns (status, revised_text_or_None)."""
        v = llm.chat(SMALL, A.VERIFY, A.ctx_notes(notes) + "\nStudent: " + turn["text"] + "\n\nDraft reply:\n" + draft,
                     L, agent="verifier")
        head = re.sub(r"[^A-Z:]", "", v[:20].upper())
        if head.startswith("APPROVED"):
            return "approved", None
        m = re.search(r"REVISED\s*:\s*", v, re.I)
        if m and v[m.end():].strip():
            return "revised", v[m.end():].strip()
        return "unparsed", None

    def quiz(self, concept, notes, L):
        if self.het:  # retrieve-don't-generate: serve an unseen, pre-validated bank item (no LLM)
            pool = [q for q in self.course.questions.values() if q["concept"] == concept and q["id"] not in self.served_q]
            pool = pool or [q for q in self.course.questions.values() if q["concept"] == concept]
            q = pool[0]
            self.served_q.add(q["id"])
            return f"QUESTION: {q['text']}\nANSWER: {q['answer']}"
        return llm.chat(self.assess_m, A.ASSESS_GEN, A.ctx_notes(notes) + f"\nTopic: {concept}", L, agent="assessment")

    def evaluate(self, turn, notes, L):
        q = self.course.questions[turn["qid"]]
        if self.het and q["type"] in ("num", "mcq"):  # deterministic grader, LLM only for targeted feedback
            ok, mc = grade_auto(q, turn["student_answer"])
            if ok:
                return f"VERDICT: CORRECT\nWell done: {q['answer']} is the right answer."
            hint = f"\nLikely misconception: {self.course.concepts[q['concept']]['misconceptions'][mc]}" if mc else ""
            micro = llm.chat(self.teacher_m, A.MICRO_TEACH,
                             A.ctx_notes(notes) + "\n" + A.ctx_eval(self.course, turn) + hint, L, agent="teacher-micro",
                             max_tokens=160)
            return f"VERDICT: INCORRECT\nThe correct answer is {q['answer']}. {micro}"
        return llm.chat(self.assess_m, A.ASSESS_GRADE, A.ctx_notes(notes) + "\n" + A.ctx_eval(self.course, turn),
                        L, agent="assessment")

    def mentor(self, turn, L):
        if self.het:
            b = BKT(self.course).observe(turn["history"])
            c = b.recommend()
            weak = ", ".join(f"{x} ({b.p[x]:.0%})" for x in b.weak()) or "none"
            return (f"NEXT: {c}\nYour estimated mastery is lowest on: {weak}. "
                    f"I recommend {self.course.concepts[c]['name']} because its prerequisites look solid.")
        return llm.chat(SMALL, A.MENTOR, A.ctx_history(self.course, turn) +
                        "\n\nStudent: " + turn["text"], L, agent="mentor")

    # --- orchestration ------------------------------------------------------
    def _serve(self, turn, L):
        qv = self.ret.query_vec(turn["text"], L)
        intent, concept = self.router.route(turn, qv)
        if intent == "evaluate" and not turn.get("qid"):
            intent = "doubt"
        if intent == "next" and not turn.get("history"):
            intent = "explain"
        cacheable = intent in ("explain", "doubt") and self.cache is not None
        if cacheable:
            hit, src, sim = self.cache.get(qv, intent, concept)
            if hit:
                return {"response": hit, "route": intent, "concept": concept, "cache_hit": True, "cache_src": src,
                        "cache_sim": sim}
        notes = self.ret.format(self.ret.top(qv)) if self.use_rag else ""

        if self.selective:
            resp = {"explain": lambda: self.teacher(turn, notes, L),
                    "doubt": lambda: self.doubt(turn, concept, notes, L),
                    "quiz": lambda: self.quiz(concept, notes, L),
                    "evaluate": lambda: self.evaluate(turn, notes, L),
                    "next": lambda: self.mentor(turn, L)}[intent]()
            extra = {}
            if self.collab and intent in ("explain", "doubt"):
                status, revised = self.verify(turn, notes, resp, L)
                extra = {"verifier": status, "escalated": False}
                if self.collab == "verify" and status == "revised":
                    resp = revised
                elif self.collab == "escalate" and status != "approved":
                    resp = (self.teacher(turn, notes, L, model=LARGE) if intent == "explain"
                            else self.doubt(turn, concept, notes, L, model=LARGE))
                    extra["escalated"] = True
        else:  # ablation: activate every specialist, then merge with an LLM synthesiser
            outs = {"Teacher": self.teacher(turn, notes, L), "Doubt-Solver": self.doubt(turn, concept, notes, L),
                    "Assessment": self.evaluate(turn, notes, L) if turn.get("qid") else self.quiz(concept, notes, L)}
            if turn.get("history"):
                outs["Mentor"] = self.mentor(turn, L)
            merged = "\n\n".join(f"### {k}\n{v}" for k, v in outs.items())
            extra = {}
            resp = llm.chat(SMALL, A.SYNTH if self.synth_cap else A.SYNTH_NOCAP, A.user_msg(self.course, turn, notes) + f"\n\nSpecialist outputs:\n{merged}",
                            L, agent="synthesiser", max_tokens=400 if self.synth_cap else 800)
        if cacheable:
            self.cache.put(qv, intent, concept, resp, turn["id"])
        return {"response": resp, "route": intent, "concept": concept, "cache_hit": False, **extra}


def build_all(shared):
    return {
        "B1-Single-L": SingleTutor(shared, LARGE, "B1-Single-L"),
        "B1-Single-S": SingleTutor(shared, SMALL, "B1-Single-S"),
        "B2-MAS-L": ConventionalMAS(shared),
        "F-MALF": FMALF(shared),
        "F-MALF-noCache": FMALF(shared, "F-MALF-noCache", cache=False),
        "F-MALF-noRAG": FMALF(shared, "F-MALF-noRAG", rag=False),
        "F-MALF-allAgents": FMALF(shared, "F-MALF-allAgents", selective=False),
        "F-MALF-homog3B": FMALF(shared, "F-MALF-homog3B", heterogeneous=False),
        # round 2 (supervisor comments; see results/round2/PREREGISTRATION.md)
        "F-MALF-rerun": FMALF(shared, "F-MALF-rerun"),
        "F-MALF-allAgents-noCap": FMALF(shared, "F-MALF-allAgents-noCap", selective=False, synth_cap=False),
        "F-MALF-verify": FMALF(shared, "F-MALF-verify", collab="verify"),
        "F-MALF-escalate": FMALF(shared, "F-MALF-escalate", collab="escalate"),
        # same-day timing controls (GPU-seconds drift between days; tokens/FLOPs do not)
        "F-MALF-rerun2": FMALF(shared, "F-MALF-rerun2"),
        "B1-Single-L-rerun": SingleTutor(shared, LARGE, "B1-Single-L-rerun"),
        "F-MALF-allAgents-rerun": FMALF(shared, "F-MALF-allAgents-rerun", selective=False),
        "B1-Single-S-rerun": SingleTutor(shared, SMALL, "B1-Single-S-rerun"),
        "B2-MAS-L-rerun": ConventionalMAS(shared, name="B2-MAS-L-rerun"),
        "F-MALF-allAgents-noCap-rerun": FMALF(shared, "F-MALF-allAgents-noCap-rerun", selective=False, synth_cap=False),
        "F-MALF-verify-rerun": FMALF(shared, "F-MALF-verify-rerun", collab="verify"),
        "F-MALF-escalate-rerun": FMALF(shared, "F-MALF-escalate-rerun", collab="escalate"),
        "F-MALF-rerun3": FMALF(shared, "F-MALF-rerun3"),
        "F-MALF-noCache-rerun": FMALF(shared, "F-MALF-noCache-rerun", cache=False),
        "F-MALF-noRAG-rerun": FMALF(shared, "F-MALF-noRAG-rerun", rag=False),
        "F-MALF-homog3B-rerun": FMALF(shared, "F-MALF-homog3B-rerun", heterogeneous=False),
    }

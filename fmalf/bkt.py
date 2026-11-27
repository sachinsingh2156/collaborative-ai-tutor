"""Mentor agent's student model: Bayesian Knowledge Tracing (Corbett & Anderson, 1994). No LLM."""

GUESS = {"num": 0.05, "short": 0.1}


def guess_for(q):
    if q["type"] == "mcq":
        return 1.0 / q["text"].count("(")  # number of options
    return GUESS[q["type"]]


class BKT:
    def __init__(self, course, p_init=0.4, p_transit=0.0, slip=0.1, mastered=0.6):
        self.course, self.slip, self.p_transit, self.mastered = course, slip, p_transit, mastered
        self.p = {c: p_init for c in course.order}

    def update(self, qid, correct):
        q = self.course.questions[qid]
        c, g, s = q["concept"], guess_for(q), self.slip
        pl = self.p[c]
        if correct:
            post = pl * (1 - s) / (pl * (1 - s) + (1 - pl) * g)
        else:
            post = pl * s / (pl * s + (1 - pl) * (1 - g))
        self.p[c] = post + (1 - post) * self.p_transit

    def observe(self, history):
        for h in history:
            self.update(h["qid"], h["correct"])
        return self

    def weak(self):
        return [c for c in self.course.order if self.p[c] < self.mastered]

    def frontier(self):
        pre = {c: self.course.concepts[c]["prereqs"] for c in self.course.order}
        return [c for c in self.course.order
                if self.p[c] < self.mastered and all(self.p[x] >= self.mastered for x in pre[c])]

    def recommend(self):
        # prerequisite-first: the earliest weak concept (in curriculum order) whose prerequisites are mastered
        fr = self.frontier()
        if fr:
            return fr[0]
        return min(self.weak() or self.course.order, key=lambda c: self.p[c])

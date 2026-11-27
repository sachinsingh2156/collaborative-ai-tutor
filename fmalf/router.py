"""Coordinator: zero-LLM intent + concept router (rules first, embeddings as fallback)."""
import re

INTENT_RULES = [
    ("evaluate", r"my answer|is this right|is my answer"),
    ("next", r"study next|learn next|what should i (?:study|learn|do) next|next topic"),
    ("quiz", r"quiz me|practice (?:question|problem)|test me|test my|give me a (?:quick )?question"),
    ("doubt", r"^(?:isn't|doesn't|does |do |shouldn't|should |are there|can a |is it |if )|\bi thought\b|\bi got\b|"
              r"why can't|instead of|and not\b|\beven need\b|should i\b|\bif (?:it|they|i|the|attention)\b|"
              r"won't|how are the weights|what does a pooling layer learn"),
]

CONCEPT_KEYWORDS = [  # most specific first
    ("transformer", r"transformer|multi-head|positional|causal mask|decoder|d_model|attention head|each head"),
    ("lstm", r"lstm|forget gate|cell state|\bgates?\b"),
    ("attention", r"attention|sqrt\(d_k\)|d_k|quer(?:y|ies)|softmax"),
    ("rnn", r"\brnns?\b|recurrent|hidden state|time step|through time|bptt"),
    ("pooling", r"pool"),
    ("conv", r"\bconv|cnn|filter|kernel|stride|padding|5x5|3x3"),
    ("backprop", r"gradient|backprop|learning rate|\bloss\b|chain rule|sigmoid derivative"),
    ("perceptron", r"perceptron|relu|sigmoid|tanh|activation|bias|linear layers|neuron"),
]


class Router:
    def __init__(self, course, retriever=None):
        self.course, self.retriever = course, retriever

    def intent(self, text):
        t = text.lower().strip()
        for name, pat in INTENT_RULES:
            if re.search(pat, t):
                return name
        return "explain"

    def concept(self, text, qv=None):
        t = text.lower()
        for cid, pat in CONCEPT_KEYWORDS:
            if re.search(pat, t):
                return cid
        if qv is not None and self.retriever is not None:  # fallback: nearest note's concept
            return self.retriever.top(qv, 1)[0][0]
        return None

    def route(self, turn, qv=None):
        intent = self.intent(turn["text"])
        if turn.get("qid"):  # the session knows which quiz item the student is answering
            return intent, self.course.questions[turn["qid"]]["concept"]
        return intent, self.concept(turn["text"], qv)

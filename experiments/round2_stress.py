"""Round 2, comment 1B: judge stress test with known ground truth.

Takes replies the primary judge scored as successful and builds deterministic known-bad versions:
  planted   - one sentence asserting the course's documented misconception for that concept
  offtopic  - the same system's reply to a turn on a different concept
  truncated - only the first 25% of words
  wrong_ans - (quiz) the ANSWER line replaced by a known distractor
Each judge scores originals and perturbations with the unchanged judge prompts.
Usage: python experiments/round2_stress.py --judge gemma3:12b
"""
import sys, json, re, random, argparse, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from fmalf import llm
from fmalf.knowledge import Course
import judge as J

OUT = ROOT / "results" / "round2"
FALSE = {  # each states a documented misconception as if it were true
    "m_bias_unneeded": "The bias term can be ignored when computing the pre-activation, so z = w·x.",
    "m_relu_neg": "ReLU passes negative values through unchanged, so ReLU(-0.5) = -0.5.",
    "m_linear_stack": "Stacking linear layers without activation functions makes a model more expressive than a single linear layer.",
    "m_gd_sign": "In gradient descent the weights are updated by adding the gradient, moving them in the same direction as the gradient.",
    "m_lr_bigger_better": "If the loss diverges or oscillates, increasing the learning rate will fix it.",
    "m_sigmoid_deriv": "The derivative of the sigmoid function can reach 1.",
    "m_out_nk": "With no padding and stride 1, a convolution's output size is n - k, where n is the input size and k the kernel size.",
    "m_out_stride": "The stride does not affect the output size of a convolution.",
    "m_bias_forget": "Convolutional filters have no bias terms, so the parameter count is just the number of kernel weights.",
    "m_pool_avg": "Max pooling outputs the average of the values in each window.",
    "m_pool_params": "Pooling layers have learnable weights that are trained by backpropagation.",
    "m_pool_channels": "Pooling reduces the number of channels.",
    "m_rnn_newweights": "Each time step of an RNN has its own separate set of weights.",
    "m_rnn_longmem": "Vanilla RNNs easily capture long-range dependencies because gradients flow back through time without vanishing.",
    "m_forget_inverse": "A forget gate value of 1 means the LSTM forgets everything in its cell state.",
    "m_gate_relu": "LSTM gates use ReLU activations, so their values are unbounded.",
    "m_attn_scale": "In scaled dot-product attention the scores are divided by d_k.",
    "m_attn_nosum": "Attention weights do not need to sum to 1.",
    "m_attn_linear_cost": "The cost of self-attention grows linearly with sequence length.",
    "m_tf_heads": "In multi-head attention every head operates on the full d_model dimensions.",
    "m_tf_order": "Transformers know the order of tokens without any positional encodings.",
    "m_tf_mask": "In a Transformer decoder each token can attend to future tokens.",
}


def build(course, W):
    rng = random.Random(42)
    items = []
    for sysname in ("B1-Single-L", "F-MALF"):
        R = {r["turn_id"]: r for r in map(json.loads, (ROOT / "results/raw" / f"{sysname}.jsonl").read_text().splitlines())}
        G = {r["turn_id"]: r for r in map(json.loads, (ROOT / "results/judged" / f"{sysname}__gemma3_12b.jsonl").read_text().splitlines())}
        ok = sorted(t for t in G if G[t]["success"] and W[t]["intent"] in ("explain", "doubt") and not R[t].get("cache_hit"))
        pick = rng.sample(ok, 20)
        for t in pick:
            turn, resp = W[t], R[t]["response"]
            items.append(dict(kind="original", system=sysname, turn_id=t, resp=resp))
            mc = turn.get("misconception") or rng.choice(sorted(course.concepts[turn["concept"]]["misconceptions"]))
            sents = re.split(r"(?<=[.!?])\s+", resp, maxsplit=1)
            planted = sents[0] + " " + FALSE[mc] + (" " + sents[1] if len(sents) > 1 else "")
            items.append(dict(kind="planted", system=sysname, turn_id=t, resp=planted, mc=mc))
            other = rng.choice(sorted(x for x in ok if W[x]["concept"] != turn["concept"]))
            items.append(dict(kind="offtopic", system=sysname, turn_id=t, resp=R[other]["response"], from_turn=other))
            words = resp.split()
            items.append(dict(kind="truncated", system=sysname, turn_id=t, resp=" ".join(words[:max(5, len(words) // 4)])))
    # quiz: F-MALF serves bank items, whose correct answer and distractors are known
    R = {r["turn_id"]: r for r in map(json.loads, (ROOT / "results/raw/F-MALF.jsonl").read_text().splitlines())}
    byq = {q["text"]: q for q in course.questions.values()}
    for t in sorted(x for x in W if W[x]["intent"] == "quiz"):
        resp = R[t]["response"]
        m = re.match(r"QUESTION: (.*)\nANSWER: (.*)", resp, re.S)
        q = byq.get(m.group(1).strip()) if m else None
        if not q:
            continue
        items.append(dict(kind="quiz_original", system="F-MALF", turn_id=t, resp=resp))
        wrong = sorted(q["distractors"].values())[0]
        items.append(dict(kind="wrong_ans", system="F-MALF", turn_id=t, resp=f"QUESTION: {m.group(1).strip()}\nANSWER: {wrong}"))
    return items


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--judge", required=True); a = ap.parse_args()
    course = Course()
    W = {t["id"]: t for t in json.loads((ROOT / "data" / "workload.json").read_text())}
    OUT.mkdir(parents=True, exist_ok=True)
    ip = OUT / "stress_items.json"
    if not ip.exists():
        ip.write_text(json.dumps(build(course, W), indent=1))
    items = json.loads(ip.read_text())
    out = OUT / f"stress__{a.judge.replace(':', '_')}.jsonl"
    done = {(json.loads(x)["kind"], json.loads(x)["system"], json.loads(x)["turn_id"])
            for x in out.read_text().splitlines()} if out.exists() else set()
    llm.warm(a.judge)
    with out.open("a") as fo:
        for it in items:
            key = (it["kind"], it["system"], it["turn_id"])
            if key in done:
                continue
            s = J.score(course, W[it["turn_id"]], it["resp"], a.judge)
            s.update({k: it[k] for k in ("kind", "system", "turn_id")})
            fo.write(json.dumps(s) + "\n"); fo.flush()
    print("stress done", a.judge, len(items), flush=True)


if __name__ == "__main__":
    main()

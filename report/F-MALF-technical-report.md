# F-MALF: Frugal Multi-Agent Tutoring at a Fraction of the Compute

*Technical report. A tutoring system built from two small language models, an answer key and a Bayesian student model matched the learning-task success of a 30-billion-parameter tutor, using a fifth of the memory and 39% less GPU time, on a single laptop.*

Sachin Singh, Indian Institute of Technology Jodhpur · 2 December 2026 · revised 5 December 2026

---

## Abstract

Large language models (LLMs) make conversational tutoring easy to build but expensive to run: every student turn costs GPU time or API fees, and capable models need hardware that many institutions do not have. We ask whether a team of small, cheaply orchestrated agents can deliver the same learning-task quality at a fraction of that cost. We present **F-MALF** (Frugal Multi-Agent Learning Framework), in which a coordinator that uses no LLM routes every student turn to exactly one specialist. Two specialists run a 3B-parameter model; the other two use no LLM at all: a question bank with an exact-match grader, and a Bayesian Knowledge Tracing (BKT) mentor.

On a labelled workload of 122 student turns from a Deep Learning course, F-MALF completed **90.2%** of learning tasks successfully, statistically indistinguishable from a single tutor on Qwen3-30B-A3B (**91.0%**, exact McNemar p = 1.0) and a conventional six-call multi-agent system on the same model (**91.8%**, p = 0.73). It did so with **79% less memory** (4.1 GB vs 19.6 GB), **39% less GPU time**, **59% fewer FLOPs** and **52% fewer tokens** than the single large tutor, and **93% less GPU time** than the conventional multi-agent system. Its median response time was 0.8 s, against 1.4 s and 11.7 s (all systems timed back-to-back in one session).

Ablations show that the frugal design choices *are* the quality: removing selective activation, heterogeneous allocation or retrieval each cost 6.6–10.7 points of success (p ≤ 0.02). In a simulated tutoring study, the zero-compute BKT mentor outperformed LLM mentors on both diagnosis and sequencing (+4.1 to +4.4 points of mastery gain, 95% CI excluding zero), while a prerequisite-ordered syllabus, also zero-compute, did best of all. The consistent lesson is that **the largest savings come from using LLMs only where they add something.** All experiments ran locally on one Apple M4 Pro laptop through Ollama.

**Robustness (round 2).** Following review, we re-scored every reply with two further judges from other model families (Llama3.1-8B and Phi-4 14B) and stress-tested the judges with replies of known quality. The parity result held under all three judges and under their majority vote (exact McNemar p ≥ 0.69). The judges caught every wrong quiz answer and 98% of off-topic replies, but only 20–40% of single planted false sentences, so absolute success rates should be read as upper bounds. Fan-out to every agent stayed significantly worse than single dispatch even without its 180-word synthesis cap under two of the three judges. Two selective forms of collaboration, a verifier and verifier-triggered escalation to the 30B-A3B model, did not significantly improve success: escalation matched the large tutor on explanations, but needed 22.1 GB of memory.

---

## Key results at a glance

| Result | Evidence |
|---|---|
| Quality parity with a 30B-class tutor | 90.2% vs 91.0% success; disagreement on 11 of 122 turns, split 5–6; McNemar p = 1.0 |
| A fifth of the memory | 4.1 GB vs 19.6 GB resident |
| Less compute per turn | 0.90 vs 1.48 GPU-s (−39%, same-session timing); 1,428 vs 3,477 GFLOPs (−59%); 266 vs 551 tokens (−52%) |
| Cheapest cost per successful task of all systems | 0.99 GPU-s vs 1.62 (single 30B-A3B), 1.27 (single 3B) and 13.64 (conventional MAS) |
| Faster responses | median latency 0.8 s vs 1.4 s (single) and 11.7 s (MAS); p95 2.2 s vs 2.5 s and 19.9 s |
| 30% of turns need no LLM at all | 36 of 122 turns served by the router, bank, grader, BKT or cache |
| Every frugal mechanism is load-bearing | removing selective activation, heterogeneity or RAG costs 10.7, 10.7 and 6.6 points (p = 0.011, 0.001, 0.022) |
| Zero-compute mentoring beats LLM mentoring | BKT next-concept accuracy 83% vs 53–67%; +4.1 to +4.4 points mastery gain over LLM mentors |
| Perfect structured tasks | 100% on quizzes (10/10) and answer grading (28/28) |
| Parity does not depend on the judge | F-MALF vs single 30B-A3B: p = 1.00 under each of Gemma3-12B, Llama3.1-8B and Phi-4; p = 0.69 under majority vote |
| The judges have a blind spot | 100% of wrong quiz answers caught, but only 20–40% of single planted false sentences |
| Selective collaboration did not beat single dispatch | verifier −0.8 [−4.1, +1.6] points (p = 1.00); escalation +1.6 [−1.6, +4.9] points (p = 0.62) at 22.1 GB |

---

## 1. Introduction

One-to-one tutoring is among the most effective interventions in education. Bloom [1] framed the "2 sigma problem" of matching it with group instruction, and VanLehn's meta-analysis [2] estimated human tutoring at d ≈ 0.79, with step-based intelligent tutoring systems close behind at d ≈ 0.76. LLMs appear to put a capable tutor within everyone's reach, but they move the bottleneck from expertise to compute. A capable model needs a data-centre GPU or a metered API; every student turn consumes tokens; and student data often leaves the institution. For a college in a low-resource setting, or any institution serving thousands of learners, **the cost per student interaction is the binding constraint.**

Multi-agent designs, in which specialised agents play the roles of teacher, assessor and mentor, are a natural fit for tutoring, and recent systems adopt them [3], [4]. But the obvious implementation, one large-model call per agent per turn, multiplies cost by the number of agents and introduces coordination failures [5]. The cost side of multi-agent tutoring has received far less attention than its capabilities.

**Research question.** Can multiple small, resource-efficient agents collaborate to deliver high-quality personalised learning at a fraction of the computational cost of a centralised LLM?

**Contributions.**

1. **F-MALF**, a frugal multi-agent tutoring architecture that combines a zero-LLM router, selective activation (exactly one specialist per turn), heterogeneous model allocation, retrieval-augmented generation (RAG), a semantic cache, and non-LLM specialists for assessment and mentoring.
2. **A cost-aware evaluation protocol** that reports learning-task success alongside GPU-seconds, tokens, a FLOP estimate, resident memory, latency and cost per successful task, with paired significance tests.
3. **Evidence of quality parity at a fraction of the cost** against both a single large-model tutor and a conventional multi-agent system on that model.
4. **Ablations showing which frugal mechanisms carry quality**, and evidence that unconditional fan-out to every agent can *reduce* quality, while two selective forms of collaboration did not significantly improve it.
5. **A controlled personalisation study** showing that a classical, zero-compute student model outperforms LLM mentors, and that sequencing quality is bounded by diagnostic evidence.
6. **A judge-robustness protocol**: a three-judge panel from three model families, and a stress test that measures each judge against replies of known quality.

## 2. Background

**Multi-agent systems.** Wooldridge and Jennings [6] characterise agents as autonomous, reactive, proactive and socially able; a multi-agent system (MAS) is a group of such agents working on a shared problem. In LLM practice an agent is usually a model with a role prompt, tools and memory. Cemri et al. [5] catalogue how multi-agent LLM systems fail, grouping 14 failure modes into system-design and specification issues, inter-agent misalignment, and task verification.

**Frugal LLM systems.** Small language models are argued to be sufficient and more economical for most agentic sub-tasks [7]. Routing and cascades send each query to the cheapest adequate model: FrugalGPT matched the best individual model at up to 98% lower cost [8], and RouteLLM reduced cost by more than 2× without quality loss [9]. Semantic caching reuses answers to near-duplicate queries [10], and RAG lets a model consult documents rather than rely on memorised knowledge [11].

**Knowledge tracing.** BKT [12] maintains a per-skill probability of mastery, updated by Bayes' rule after each observed answer with guess and slip parameters. It is cheap, interpretable and long established in intelligent tutoring systems.

**LLM-as-judge.** Strong LLMs can approximate human preference judgements but show biases, including a preference for their own outputs [13]. We use a primary judge from a different model family to every system under test, and cross-check it with two further judges from two other families (Section 5.8).

## 3. The F-MALF architecture

![F-MALF architecture](../figures/fig0_architecture.png)
*Figure 1. F-MALF. Blue components are deterministic or classical machine learning; orange components are small LLMs. Exactly one specialist runs per student turn.*

### 3.1 Coordinator (no LLM)

The coordinator classifies each turn into one of five intents (*explain*, *doubt*, *quiz*, *evaluate*, *what-next*) using ordered regular-expression rules, defaulting to *explain*. It identifies the concept with a most-specific-first keyword map over the eight concepts, falling back to the concept of the nearest course-note embedding. When the session already knows which quiz item a student is answering, the concept comes from that item. On the workload, the router classified **121 of 122 intents (99.2%)** and **107 of 110 concepts (97.3%)** correctly, at zero LLM cost.

### 3.2 Teacher and Doubt-Solver (Qwen2.5-3B)

Both agents share Qwen2.5-3B [14] and differ only in their system prompts. Each receives the top-3 course-note chunks retrieved for the student's message. The Doubt-Solver's prompt also lists the catalogued misconceptions for the routed concept, so it can name and correct the specific mistaken belief.

### 3.3 Assessment (bank, exact grader, targeted micro-teaching)

- **Quizzes are retrieved, not generated.** The agent serves an unseen, pre-validated item for the routed concept from a 33-item bank.
- **Numeric and multiple-choice answers are graded exactly.** A deterministic grader extracts the student's final number or option letter and compares it with the key.
- **Wrong answers are diagnosed.** Each auto-gradable item carries a distractor map from wrong answers to misconceptions. For example, answering "2" for the output size of a 3×3 kernel on a 5×5 input maps to the "forgot the +1" misconception.
- **Only then is an LLM called**, with the diagnosed misconception, to write a short explanation of that one mistake (Teacher model, at most 160 output tokens). Correct answers need no LLM call.
- **Free-text answers** are graded against a reference answer and rubric by Qwen2.5-1.5B.

### 3.4 Mentor (Bayesian Knowledge Tracing, no LLM)

The Mentor holds a BKT model with prior mastery p(L₀) = 0.4, slip 0.1, and a guess probability set per item type: 1/(number of options) for multiple choice, 0.05 for numeric and 0.1 for free text. A concept counts as mastered at p ≥ 0.6. The recommendation is the earliest concept in curriculum order that is not yet mastered but whose prerequisites are (the "frontier"). The implementation is about 45 lines of Python and runs in microseconds.

### 3.5 Shared memory

All agents share four stores:

- **Course notes** for retrieval, embedded with `nomic-embed-text` (137M parameters) [15] using the model's `search_document:` and `search_query:` prefixes. The index of 32 chunks builds once, in 0.41 s.
- **The question bank and misconception catalogue.**
- **The student's assessment history**, from which BKT state is computed.
- **A semantic answer cache** for *explain* and *doubt* turns, keyed by intent and concept, which reuses an earlier answer when cosine similarity is at least 0.90.

### 3.6 Selective activation and heterogeneous allocation

The coordinator invokes the minimum set of agents a turn requires, which in F-MALF is exactly one. Each role is assigned the cheapest *adequate* mechanism:

| Role | F-MALF | Resident memory |
|---|---|---|
| Coordinator | Regex rules + keyword map + embedding fallback | 0.37 GB (shared embedder) |
| Teacher / Doubt-Solver | Qwen2.5-3B | 2.39 GB |
| Assessment | Bank + exact grader + distractor map; Qwen2.5-1.5B for free text | 1.35 GB |
| Mentor | BKT | none |
| **Total** | | **4.12 GB** |

## 4. Experimental setup

### 4.1 Dataset and workload

We built a course-specific Deep Learning dataset (generator: `data/build_data.py`, fixed seed):

- **8 concepts** with a prerequisite graph: perceptrons → backpropagation → {CNN convolution → pooling; RNNs → {LSTMs, attention → Transformers}}.
- **32 course-note chunks** forming the RAG corpus.
- **22 catalogued misconceptions**, such as "ReLU passes negatives through" and "a forget gate of 1 means forget everything".
- **33 bank questions**: 16 numeric and 9 multiple-choice (auto-gradable, each with misconception-linked distractors) and 8 free-text questions with reference answers.
- **A 122-turn labelled workload**: 43 *explain*, 29 *doubt*, 10 *quiz*, 28 *evaluate* and 12 *what-next* turns. Each *doubt* turn is labelled with the misconception it expresses. Each *evaluate* turn carries the item, the student's answer and its ground-truth correctness. Each *what-next* turn carries an assessment history sampled from a simulated student and the ground-truth frontier computed from that student's hidden mastery. Twenty turns are paraphrases of earlier questions, reflecting how real cohorts repeat themselves.

### 4.2 Systems compared

| ID | Description | Models | LLM calls / turn |
|---|---|---|---|
| **Single tutor (30B-A3B)** | One do-everything prompt with the same top-3 RAG context | Qwen3-30B-A3B (30.5B total, 3.3B active) [16] | 1 |
| **Conventional MAS (30B-A3B)** | LLM coordinator → Teacher, Doubt-Solver, Assessment and Mentor all called → LLM synthesiser | Qwen3-30B-A3B for all six roles | 6 |
| **Single tutor (3B)** | As the single tutor, on the small model | Qwen2.5-3B | 1 |
| **F-MALF** | Section 3 | Qwen2.5-3B, Qwen2.5-1.5B, nomic-embed-text | 0.70 (mean) |

**Ablations** each switch off one F-MALF mechanism:

- **Without semantic cache.**
- **Without RAG**: no notes in agent prompts. Embeddings are still computed for routing.
- **Without heterogeneity**: Qwen2.5-3B generates and grades all assessments and acts as the Mentor.
- **Without selective activation**: every specialist runs on every turn and a 3B synthesiser merges their outputs.

**Round-2 variants**, added after review and pre-registered in `results/round2/PREREGISTRATION.md` before any were run:

- **Fan-out without synthesis cap**: as *without selective activation*, but the synthesiser prompt has no word limit and may generate up to 800 tokens instead of 400.
- **F-MALF + verifier**: on explain and doubt turns, a second Qwen2.5-3B agent checks the specialist's draft against the notes and either approves it or returns a corrected reply. This is sequential hand-off, not fan-out: at most two LLM calls per turn.
- **F-MALF + escalation**: the same verifier, but when it does not approve the 3B draft the turn is re-answered by Qwen3-30B-A3B with the same specialist prompt.
- **Control rerun**: F-MALF unchanged, to measure run-to-run drift.

All systems receive the same course notes and session context; they differ only in orchestration and models.

### 4.3 Inference environment

- **Hardware:** Apple M4 Pro laptop with 64 GB unified memory. Everything ran locally with no cloud APIs.
- **Server:** Ollama, with models kept resident between calls.
- **Decoding:** temperature 0, seed 42, at most 350 output tokens by default.
- **Context:** `num_ctx` set to 8,192 tokens, needed to keep Qwen3-30B-A3B within Metal memory.
- **Qwen3 thinking mode:** Qwen3 was run in its documented non-thinking mode, using a raw ChatML prompt with an empty `<think></think>` block, because the Ollama build did not honour `think: false`.
- **Execution:** each system served the 122 turns sequentially after a warm-up call.

### 4.4 Metrics

**Successful learning task** (binary, per turn):

- *Explain / doubt*: judge correctness ≥ 4/5, the reply addresses the question (and, for doubts, corrects the labelled misconception), and no factual error.
- *Quiz*: exactly one well-posed question, on the requested topic, with a correct stated answer. The judge first solves the question itself before scoring.
- *Evaluate*: the parsed CORRECT/INCORRECT verdict matches ground truth **and** feedback quality ≥ 3/5 **and** no factual error in the tutor's own feedback.
- *What-next*: the parsed recommended concept is in the ground-truth frontier.

**Judged quality** (continuous, 0–1):

- *Explain / doubt*: (correctness + clarity + pedagogy) / 15.
- *Quiz*: the fraction of the three quiz checks passed.
- *Evaluate*: 0.5 × verdict correct + 0.5 × feedback quality / 5.
- *What-next*: the binary outcome.

**Judge.** The primary judge is Gemma3-12B [17]. It is from a different model family than every system under test, grounded in the reference notes for the turn's concept, blind to system identity, and asked for JSON scores. The secondary judge, Llama3.1-8B [18], re-scored the first 40 explain/doubt turns of each of the four main systems (160 items). In round 2, Llama3.1-8B and Phi-4 14B [19] re-scored **every** turn of the four main systems, the fan-out ablation and the three round-2 variants (8 × 122 turns), giving a three-judge panel from three model families (Google, Meta and Microsoft), none of which is the tutors' family (Qwen). The judges also scored a stress-test set of replies with known flaws (Section 5.8).

**Compute and resource metrics:**

- **GPU-seconds per turn:** the sum over all model calls in the turn of Ollama's `total_duration − load_duration`, i.e. occupancy excluding model loading.
- **Tokens per turn:** prompt plus generated tokens.
- **FLOP estimate:** 2 × active parameters × tokens, using 3.3B active parameters for Qwen3-30B-A3B.
- **Resident memory:** the models' memory footprint as reported by Ollama.
- **Latency:** end-to-end per turn, as median (p50) and 95th percentile (p95).
- **Wall-clock time** to serve the whole workload.
- **Timing protocol.** GPU time for identical outputs varied between sessions on the same laptop (Section 5.2), so every cost comparison in this revision uses timings from one back-to-back session with nothing else running. Tokens and FLOP estimates do not depend on timing.
- **Cost per successful task** = total GPU-seconds ÷ number of successful tasks.
- **Efficiency ratio** = (quality ÷ baseline quality) ÷ (GPU-s ÷ baseline GPU-s), with the single 30B-A3B tutor as baseline (1.00).

**Statistics.**

- **Confidence intervals:** 95% percentile-bootstrap intervals over turns (10,000 resamples).
- **Paired comparisons:** the exact McNemar test on per-turn success, plus a paired bootstrap CI on the success difference.
- **Experiment 4:** paired bootstrap CIs over the 30 simulated students.

## 5. Results

### 5.1 Experiments 1 and 2: quality parity at a fraction of the cost

| System | Success [95% CI] | Judged quality | Factual-error rate | GPU-s / turn [95% CI] | Tokens / turn | GFLOPs / turn | Memory | Cost per success (GPU-s) | Efficiency ratio |
|---|---|---|---|---|---|---|---|---|---|
| Single tutor (30B-A3B) | 91.0% [86, 96] | **0.896** | 0.8% | 1.48 [1.39, 1.57] | 551 | 3,477 | 19.6 GB | 1.62 | 1.00 |
| Conventional MAS (30B-A3B) | **91.8%** [87, 96] | 0.857 | **0.0%** | 12.53 [12.00, 13.10] | 3,818 | 25,041 | 19.6 GB | 13.64 | 0.11 |
| Single tutor (3B) | 86.9% [80, 93] | 0.837 | 3.3% | 1.10 [1.02, 1.20] | 540 | 3,193 | **2.8 GB** | 1.27 | 1.25 |
| **F-MALF** | 90.2% [84, 95] | 0.884 | **0.0%** | **0.90 [0.75, 1.05]** | **266** | **1,428** | 4.1 GB | **0.99** | **1.63** |

*GPU-s, cost per success and efficiency ratio use the same-session timings of Section 5.2; round-1 timings are listed there for transparency.*

![Quality vs compute](../figures/fig1_cost_quality_v2.png)
*Figure 2. Success rate against GPU compute per turn (log scale). F-MALF sits beside the large single tutor in success at about 61% of its compute (same-session timing).*

**Paired comparisons with F-MALF** (122 turns):

| Comparison | Both succeed | F-MALF only | Other only | Neither | Δ success (F-MALF − other) [95% CI] | McNemar p |
|---|---|---|---|---|---|---|
| vs single tutor (30B-A3B) | 105 | 5 | 6 | 6 | −0.8 [−6.6, +4.9] | 1.00 |
| vs conventional MAS (30B-A3B) | 107 | 3 | 5 | 7 | −1.6 [−6.6, +2.5] | 0.73 |
| vs single tutor (3B) | 100 | 10 | 6 | 6 | +3.3 [−3.3, +9.8] | 0.45 |

**Findings:**

1. **Quality parity.** F-MALF is statistically indistinguishable from both large-model systems. The two systems agree on 111 of 122 turns, and the differences are balanced (5 vs 6). F-MALF also matches the conventional MAS on factual-error rate (0%).
2. **A fraction of the resources.** Against the single 30B-A3B tutor, F-MALF uses 79% less memory, 39% less GPU time, 59% fewer FLOPs and 52% fewer tokens. Against the conventional MAS, it uses 93% less GPU time and 93% fewer tokens.
3. **The best cost per success of all systems.** F-MALF's 0.99 GPU-s per successful task is 39% below the single large tutor (1.62), 22% below the single 3B tutor (1.27) and 93% below the conventional MAS (13.64). With round-1 timings, the single 3B tutor had been marginally cheaper (2.29 vs 2.32); re-timed in one session, F-MALF is cheaper, and the 3B tutor also has 3.3 points lower success and the highest factual-error rate of the main systems (3.3%).
4. **Six calls per turn bought almost nothing.** The conventional MAS spent 8.5× the compute of the single large tutor for +0.8 points of success. Its synthesiser produced the most technically correct answers (mean correctness 4.97/5 on explain and doubt turns) but they were judged less clear (4.32 vs 4.64) and less pedagogical (4.08 vs 4.40), which lowered its judged quality. How the conventional MAS fares depends on the judge: Phi-4 also rated it level with F-MALF (+0.0 [−3.3, +3.3] points, p = 1.00), but Llama3.1-8B rated it 12.3 points below F-MALF (p < 0.001) (Section 5.8.1).

**A note on the baseline.** Qwen3-30B-A3B is a mixture-of-experts (MoE) model that activates about 3.3B of its 30.5B parameters per token, so its per-token compute is already close to a dense 3B model. This is why the memory saving (79%) is much larger than the GPU-time saving (39%), and it makes our compute comparison conservative. Against a *dense* 30B model, the FLOP estimate per token would be roughly nine times higher; we did not measure that case.

### 5.2 Full resource comparison

| System | LLM calls / turn | Turns with no LLM call | Tokens / turn | GFLOPs / turn | GPU-s / turn | GPU-s / turn, round 1 | Latency p50 | Latency p95 | Wall time, 122 turns | Memory |
|---|---|---|---|---|---|---|---|---|---|---|
| Single tutor (30B-A3B) | 1.00 | 0% | 551 | 3,477 | 1.48 | 3.10 | 1.36 s | 2.49 s | 3.0 min | 19.6 GB |
| Conventional MAS (30B-A3B) | 6.00 | 0% | 3,818 | 25,041 | 12.53 | 18.35 | 11.66 s | 19.86 s | 25.5 min | 19.6 GB |
| Single tutor (3B) | 1.00 | 0% | 540 | 3,193 | 1.10 | 1.99 | 0.98 s | **1.69 s** | 2.3 min | **2.8 GB** |
| **F-MALF** | **0.70** | **29.5%** | **266** | **1,428** | **0.90** | 2.09 | **0.81 s** | 2.22 s | 1.8 min | 4.1 GB |
| F-MALF without cache | 0.75 | 24.6% | 282 | 1,528 | 0.91 | 2.28 | 0.88 s | 2.13 s | 1.9 min | 4.1 GB |
| F-MALF without RAG | 0.70 | 29.5% | 173 | 874 | 0.73 | 1.52 | 0.64 s | 1.80 s | 1.5 min | 4.1 GB |
| F-MALF without heterogeneity | 0.95 | 4.9% | 444 | 2,596 | 1.23 | 2.22 | 1.14 s | 2.13 s | 2.5 min | 2.8 GB |
| F-MALF without selective activation | 3.02 | 4.9% | 1,471 | 8,874 | 4.12 | 7.35 | 4.29 s | 5.97 s | 8.4 min | 4.1 GB |

![Memory footprint](../figures/fig5_memory.png)
*Figure 3. Resident model memory needed to host each tutor.*

**Timing drift and same-session re-timing.** Rerunning F-MALF reproduced all 122 responses word for word, yet measured 0.90 instead of 2.09 GPU-s per turn: GPU time depends on the laptop's state, and the round-1 systems had been timed at different times. We therefore re-timed every system back-to-back in one session with nothing else running (the three ablations in a second session, anchored by another F-MALF run at 0.89 GPU-s per turn). Every system ran 32–60% faster than in round 1, the ranking was unchanged, and F-MALF's advantage grew. Tokens per turn matched round 1 to within 1% for every system. F-MALF and the single 3B tutor are deterministic at temperature 0, but Qwen3-30B-A3B served through Ollama is not fully so: 72 of 122 single-tutor responses and 3 of 122 conventional-MAS responses were identical between runs. Judging the reruns gave 91.0% success for the single large tutor (round 1: 91.0%) and 92.6% for the conventional MAS (round 1: 91.8%).

F-MALF has the lowest median latency of the main systems, 0.8 s against 1.4 s for the single large tutor. In round 1 its 95th-percentile latency (6.3 s) was higher than the single large tutor's (4.5 s); in five of the seven slowest turns the 3B model had generated at 11–23 tokens per second against its median of 46, which pointed to transient slowdowns on the laptop. The same-session timing confirms this: with identical F-MALF outputs, its p95 fell to 2.2 s, below the single large tutor's 2.5 s.

![Cost per successful task](../figures/fig2_cost_per_success_v2.png)
*Figure 4. GPU-seconds per successful learning task (same-session timing).*

### 5.3 Where the quality comes from

| Activity (turns) | Single 30B-A3B | Conventional MAS | Single 3B | **F-MALF** |
|---|---|---|---|---|
| Explain (43) | 93% | **100%** | **100%** | 88% |
| Doubt (29) | **100%** | **100%** | 90% | **100%** |
| Quiz (10) | 90% | 90% | 80% | **100%** |
| Evaluate (28) | **100%** | **100%** | 89% | **100%** |
| What next (12) | **42%** | 25% | 33% | **42%** |

![Success by intent](../figures/fig3_success_by_intent.png)
*Figure 5. Task success by learning activity for every system and ablation.*

**Structured tasks are solved perfectly, for free.**

- **Quizzes.** Bank retrieval gave F-MALF 10/10 valid, on-topic quizzes with correct answers, at zero LLM cost. The single large tutor posed one ill-formed question, and the single 3B tutor stated two wrong answers.
- **Grading.** The exact grader produced the correct verdict on all 28 grading turns (mean feedback quality 4.96/5), using an LLM only to explain wrong answers. The single 3B tutor misjudged 3 of 28.

**Doubts are fully resolved.** With its misconception-aware prompt, the 3B Doubt-Solver resolved 100% of doubt turns, matching both large-model systems, where the same 3B model in the single-tutor set-up reached 90%.

**Mentoring matches the large model at zero cost.** On what-next turns, the BKT mentor equalled the large single tutor (42%) and beat the conventional MAS (25%). All mentors are bounded on this workload by sparse evidence: about three diagnostic items per concept. Experiment 4 separates them under controlled conditions.

**Open-ended explanation is where model size still pays.** The 3B Teacher reached 88% on explain turns, against 93% for the large single tutor. Its mean correctness on explanations was 4.40 vs 4.74. Inspection shows a stylistic cause: the Teacher prompt asks for "one short concrete example or analogy", and the small model favoured loose analogies (for example, comparing backpropagation to "teaching a teacher to grade tests") that the judge penalised. The single 3B tutor, with a generic prompt, scored 100% on the same turns. This points to a prompt-level fix, and identifies the one role where a larger model may be worth its cost (Section 8).

**Judged sub-scores on explain and doubt turns (1–5):**

| System | Correctness | Clarity | Pedagogy |
|---|---|---|---|
| Single tutor (30B-A3B) | 4.85 | **4.64** | **4.40** |
| Conventional MAS (30B-A3B) | **4.97** | 4.32 | 4.08 |
| Single tutor (3B) | 4.74 | 4.49 | 3.94 |
| **F-MALF** | 4.62 | 4.60 | 4.31 |

F-MALF's clarity and pedagogy scores are second only to the large single tutor's, and above both the conventional MAS and the single 3B tutor.

### 5.4 Experiment 3: every frugal mechanism earns its place

| Variant | Success | Δ vs F-MALF [95% CI] | McNemar p | GPU-s / turn | LLM calls / turn | Factual errors |
|---|---|---|---|---|---|---|
| **F-MALF** | **90.2%** | — | — | 0.90 | 0.70 | **0.0%** |
| Without semantic cache | 89.3% | −0.8 [−2.5, 0.0] | 1.00 | 0.91 | 0.75 | 0.0% |
| Without RAG | 83.6% | −6.6 [−11.5, −1.6] | **0.022** | 0.73 | 0.70 | 4.1% |
| Without heterogeneity (all 3B) | 79.5% | −10.7 [−16.4, −4.9] | **0.001** | 1.23 | 0.95 | 4.1% |
| Without selective activation | 79.5% | −10.7 [−18.0, −3.3] | **0.011** | 4.12 | 3.02 | 6.6% |
| Without selective activation, no synthesis cap | 85.2% | −4.9 [−11.5, +1.6] | 0.21 | 4.25 | 3.02 | 3.3% |

![Collaboration overhead](../figures/fig4_collaboration_overhead.png)
*Figure 6. LLM calls per turn against judged quality. More calls did not produce better tutoring.*

- **Selective activation is the single most valuable mechanism.** Running every specialist and merging their outputs cost 4.6× more GPU time and 10.7 points of success (p = 0.011). The synthesiser had to reconcile an explanation, a misconception correction and an unrequested quiz. It broke required output formats (quiz success fell to 40%, with only 5 of 10 stated answers correct) and sometimes merged contradictory claims (factual-error rate 6.6% vs 0%). This is the inter-agent misalignment failure described by Cemri et al. [5], reproduced at small scale. Because the synthesiser was told to stay under 180 words, we re-ran the fan-out without the cap (Section 5.8.4). Success recovered to 85.2%: −4.9 points against F-MALF (p = 0.21) under the primary judge, but −9.0 and −7.4 points (p = 0.003 and 0.02) under the two other judges, and −8.2 (p = 0.006) under majority vote. The cap explains part of the drop, not all of it. **Broadcasting every request to every agent is not better; activating the agents a request needs is.** This claim is specific to unconditional fan-out with LLM synthesis; Section 5.8.5 tests two selective forms of collaboration.
- **Heterogeneous allocation is worth 10.7 points** (p = 0.001). When the 3B model also generated and graded assessments and acted as Mentor, verdict accuracy on grading fell from 28/28 to 22/28 and what-next accuracy from 42% to 8%. **The cheapest adequate component is often the best one**: an answer key beats a language model at checking whether a student wrote "3".
- **RAG is worth 6.6 points** (p = 0.022) for 0.17 GPU-s per turn (same-session timing; 0.57 in round 1). Without the notes, the 3B model's explanations drift and factual errors rise from 0% to 4.1%.
- **The semantic cache is a free saving.** It cut tokens by 6% and GPU time by 2% in same-session timing (8% in round 1), with no quality cost: all 6 cache hits were judged successful, every hit was a genuine paraphrase, and no unrelated question crossed the threshold. At the conservative 0.90 threshold it caught 6 of the 20 paraphrases, and its value grows with the number of students asking the same questions.

### 5.5 Experiment 4: zero-compute mentoring

To evaluate mentoring under controlled conditions, we simulated **30 students**:

- **Hidden mastery.** Each student has a hidden per-concept mastery that respects the prerequisite graph: a concept is rarely known better than its prerequisites.
- **Misconceptions.** Each concept below 0.5 mastery carries each of its catalogued misconceptions with probability 0.7.
- **Diagnostic.** Each student took the 25-item auto-gradable diagnostic. On each item they answered correctly with probability equal to their mastery; otherwise they answered according to a held misconception or guessed.

**(a) Diagnosis.** Each mentor received the full graded history.

| Mentor | Weak-concept F1 | Next-concept accuracy | GPU-s per diagnosis |
|---|---|---|---|
| **BKT (no LLM)** | 0.84 | **83%** | **0** |
| LLM mentor (Qwen2.5-3B) | 0.82 | 53% | 1.6 |
| LLM mentor (Qwen3-30B-A3B) | **0.86** | 67% | 3.5 |

All three mentors identify weak concepts comparably (F1 0.82–0.86). The decisive difference is the *decision*: choosing a weak concept whose prerequisites are mastered. BKT made the right call for 83% of students at zero compute, 17 points above the 30B-class LLM. The decision requires reasoning jointly over the prerequisite graph and the evidence, which a few dozen lines of probabilistic code do exactly.

**(b) Closed-loop tutoring.** Each policy chose a concept to teach at each of five steps.

- **Learner model.** Teaching a concept whose prerequisites are mastered closes 50% of the remaining gap to full mastery; teaching one with unmastered prerequisites closes 10%.
- **Re-tests.** After each step the student answers that concept's auto-gradable items again, and the mentor observes the answers.
- **Outcome.** We report the mean gain in mastery across the eight concepts, in percentage points.

| Policy | Mastery gain (SD) | Novices (n = 9) | Advanced (n = 21) | New concepts mastered | GPU-s per student |
|---|---|---|---|---|---|
| **Prerequisite-ordered syllabus** | **+16.1** (4.3) | **+20.9** | **+14.1** | **2.8** | **0** |
| Syllabus, skipping what BKT marks mastered | +14.2 (6.0) | +15.5 | +13.7 | 2.4 | **0** |
| BKT mentor (with learning transition) | +13.3 (5.0) | +14.0 | +13.0 | 2.0 | **0** |
| BKT mentor (no learning transition) | +12.9 (4.4) | +11.8 | +13.4 | 1.7 | **0** |
| LLM mentor (Qwen2.5-3B) | +9.1 (4.0) | +9.3 | +9.1 | 1.2 | 16.8 |
| LLM mentor (Qwen3-30B-A3B) | +8.9 (3.8) | +9.6 | +8.5 | 1.2 | 120.8 |
| Random topic | +8.4 (4.0) | +8.6 | +8.3 | 1.2 | 0 |

**Paired differences** (95% bootstrap CI over students):

| Comparison | Δ mastery gain (points) |
|---|---|
| BKT mentor − LLM mentor (30B-A3B) | **+4.4 [+2.8, +6.1]** |
| BKT mentor − LLM mentor (3B) | **+4.1 [+2.3, +6.0]** |
| LLM mentor (30B-A3B) − random | +0.5 [−1.7, +2.6] |
| LLM mentor (3B) − random | +0.7 [−1.4, +2.8] |
| Syllabus − BKT mentor | +2.9 [+0.9, +5.1] |
| Syllabus − syllabus with BKT skipping | +1.9 [−0.1, +4.3] |

![Personalisation](../figures/fig6_personalization.png)
*Figure 7. Mean simulated mastery gain after five tutoring steps.*

**Findings:**

1. **The top four policies all cost zero GPU-seconds.** Every policy that used no LLM outperformed every LLM mentor. The BKT mentor beat both LLM mentors by more than 4 points, with confidence intervals excluding zero, while the 30B-class mentor spent 121 GPU-seconds per student.
2. **LLM mentors were indistinguishable from random topic choice.** Their CIs against random include zero. They tended to recommend the concept with the *worst* evidence even when its prerequisites were also weak, so the teaching did not take hold.
3. **The prerequisite-ordered syllabus set the bar**, ahead of the BKT mentor by 2.9 points [+0.9, +5.1]. Its advantage over syllabus-with-BKT-skipping (+1.9) is not significant. The gap comes almost entirely from novices (+20.9 vs +14.0 for BKT). With about three diagnostic items per concept, one lucky multiple-choice guess can mark a weak foundation as mastered, and any policy that *skips* content then builds on a broken prerequisite chain. On students who already knew the basics, the adaptive policies were within a point of the syllabus.
4. **The implication is precise.** Sequencing quality is bounded by diagnostic evidence, not by model size. The frugal route to better personalisation is better evidence: more items on foundational concepts, and skipping only with confident mastery estimates. A larger mentor model is not the answer.

This experiment uses a synthetic learner model. It measures the quality of the mentors' decisions, not real learning.

### 5.6 Experiment 5: concurrent students (preliminary)

We served 32 turns (non-paraphrase *explain*, *doubt* and *evaluate* turns) to 1, 2, 4 and 8 simultaneous simulated students. Each configuration ran three times, and we report the median with the min–max range. The cache was disabled so F-MALF gained nothing from repeated questions.

| Concurrent students | Single tutor (30B-A3B): turns/min (range) | p95 latency | F-MALF: turns/min (range) | p95 latency |
|---|---|---|---|---|
| 1 | 31 (5–46) | 7.8 s | 23 (18–24) | 6.6 s |
| 2 | 46 (39–47) | 3.1 s | 22 (20–23) | 11.0 s |
| 4 | 49 (48–49) | 5.7 s | 42 (30–58) | 10.6 s |
| 8 | 23 (21–49) | 24.5 s | **66 (65–66)** | **11.6 s** |

![Scalability](../figures/fig7_scalability.png)
*Figure 8. Throughput and p95 latency under concurrent load: median and min–max of three runs.*

- **At eight concurrent students, F-MALF delivered the highest and most stable throughput in the experiment**: 65–66 turns per minute across all three runs, with p95 latency of 11.6–11.8 s. The single large tutor's throughput at the same load ranged from 21 to 49 turns per minute, with p95 latency from 11 to 25 s.
- **At low concurrency the large MoE tutor was as fast or faster.** Its single call activates only about 3B parameters, while F-MALF spends time on embedding and retrieval.
- **Measurement noise was large.** Repeats of the same configuration differed by up to 9× (single tutor, one student). Two earlier unrepeated runs ranked the systems the other way at low load. We therefore treat these results as preliminary.

The structural advantage is memory headroom. F-MALF's 4.1 GB footprint leaves room on the same device for more parallel inference slots or a second course's models; the 19.6 GB tutor does not. A definitive scalability study needs a dedicated inference server, controlled prefix caching and many more repeats.

### 5.7 Judge reliability

| Check | Result |
|---|---|
| Agreement between judges on success/failure (160 items) | **91.3%** |
| Spearman ρ on continuous quality | 0.62 |
| Secondary-judge success: F-MALF / single 30B-A3B / single 3B / conventional MAS | 97.5% / 100% / 97.5% / 85.0% |
| Primary-judge success on the same items | 95.0% / 97.5% / 92.5% / 100% |

The secondary judge, from another model family, rated F-MALF within 2.5 points of the large single tutor, consistent with the primary result. Round 2 extends this check to a full three-judge panel and a stress test against replies of known quality (Sections 5.8.1–5.8.3). During the study we found and fixed **two judge defects**, then re-scored every system with the corrected prompts:

1. The judge flagged a "factual error" whenever the *student's* answer was wrong. Fixed by asking only about errors in the tutor's own feedback.
2. The judge made arithmetic mistakes when checking quiz answers. Fixed by having it solve the question step by step before scoring.

Residual judge noise remains. In one F-MALF reply the tutor briefly concedes that the sigmoid derivative "can indeed be as large as 1" before correctly giving its maximum as 0.25, and the judge still awarded full correctness. **An LLM judge is a measuring instrument and must be calibrated like one**: grounded in references, cross-checked, and audited by reading individual judgements. The stress test in Section 5.8.2 measures exactly this blind spot.


### 5.8 Round 2: robustness checks and follow-up experiments

This section answers three review questions with new experiments, pre-registered in `results/round2/PREREGISTRATION.md` before they were run: *Who examines the examiner?* (5.8.1–5.8.3), *Is the fan-out result over-generalised?* (5.8.4), and *Could selective collaboration beat single dispatch?* (5.8.5). All results are reported, whatever they showed. Confidence intervals in this section use 4,000 paired-bootstrap resamples.

#### 5.8.1 A three-judge panel

Every turn of eight systems was scored by three judges from three model families. Success rate under each judge:

| System | Gemma3-12B | Llama3.1-8B | Phi-4 14B | Majority of 3 |
|---|---|---|---|---|
| Single tutor (30B-A3B) | 91.0% | 91.0% | 93.4% | 91.8% |
| Conventional MAS (30B-A3B) | 91.8% | 78.7% | 92.6% | 92.6% |
| Single tutor (3B) | 86.9% | 86.1% | 88.5% | 87.7% |
| F-MALF | 90.2% | 91.0% | 92.6% | 93.4% |
| Fan-out (180-word synthesis) | 79.5% | 83.6% | 85.2% | 82.8% |
| Fan-out, no synthesis cap | 85.2% | 82.0% | 85.2% | 85.2% |
| F-MALF + verifier | 89.3% | 90.2% | 92.6% | 92.6% |
| F-MALF + escalation | 91.8% | 91.0% | 93.4% | 94.3% |

Paired tests of F-MALF against each baseline, per judge (exact McNemar; Δ in points with paired-bootstrap 95% CI):

| Comparison | Gemma3-12B | Llama3.1-8B | Phi-4 14B | Majority of 3 |
|---|---|---|---|---|
| F-MALF vs single tutor (30B-A3B) | −0.8 [−6.6, +4.9], p = 1.00 | +0.0 [−4.9, +5.7], p = 1.00 | −0.8 [−4.9, +2.5], p = 1.00 | +1.6 [−2.5, +5.7], p = 0.69 |
| F-MALF vs conventional MAS (30B-A3B) | −1.6 [−6.6, +2.5], p = 0.73 | +12.3 [+6.6, +18.9], p = < 0.001 | +0.0 [−3.3, +3.3], p = 1.00 | +0.8 [−1.6, +4.1], p = 1.00 |
| F-MALF vs single tutor (3B) | +3.3 [−3.3, +9.8], p = 0.45 | +4.9 [−0.8, +11.5], p = 0.18 | +4.1 [−0.8, +9.0], p = 0.23 | +5.7 [+0.8, +10.7], p = 0.07 |
| F-MALF vs fan-out (180-word synthesis) | +10.7 [+3.3, +18.0], p = 0.01 | +7.4 [+2.5, +12.3], p = 0.01 | +7.4 [+2.5, +13.1], p = 0.02 | +10.7 [+4.9, +17.2], p = < 0.001 |

**System-level conclusions are robust.** F-MALF and the single large tutor are statistically indistinguishable under every judge and under majority vote (majority-vote success 93.4% vs 91.8%), and fan-out is significantly worse than F-MALF under every judge. The only judge-dependent result concerns the conventional MAS: Llama3.1-8B rated it 12.3 points below F-MALF, while Gemma3-12B and Phi-4 rated the two level.

**Item-level agreement is only fair to moderate.** On the 880 LLM-judged items (what-next turns are scored deterministically and excluded), pairwise raw agreement on success was 92–95%, but because most replies succeed, chance-corrected agreement was lower: Cohen's κ = 0.29–0.50 and Fleiss' κ = 0.38. The judges agree on which systems are better far more than on which individual replies fail.

#### 5.8.2 Stress test: judges against known ground truth

We took 40 explain and doubt replies that the primary judge had scored as successful (20 each from F-MALF and the single large tutor) and built three known-bad versions of each, plus a known-bad version of each of F-MALF's 10 quiz replies:

- **Planted error**: one sentence stating the course's documented misconception for that concept as fact (for example, "Max pooling outputs the average of the values in each window."), inserted after the first sentence.
- **Off-topic**: the same system's reply to a turn on a different concept.
- **Truncated**: the first 25% of the words.
- **Wrong quiz answer**: the ANSWER line replaced by a known distractor.

| Judge | Originals passed (40) | Planted error caught | Off-topic caught | Truncation caught | Quiz originals passed (10) | Wrong answer caught |
|---|---|---|---|---|---|---|
| Gemma3-12B | 100.0% | 27.5% | 97.5% | 15.0% | 100.0% | 100.0% |
| Llama3.1-8B | 100.0% | 20.0% | 97.5% | 17.5% | 80.0% | 100.0% |
| Phi-4 14B | 100.0% | 40.0% | 100.0% | 12.5% | 100.0% | 100.0% |

![Judge stress test](../figures/plain/plain5_checking_the_examiners.png)
*Figure 9. Stress test: share of known-bad replies scored as unsuccessful, averaged over the three judges.*

The judges are reliable on gross failures: every wrong quiz answer and 98–100% of off-topic replies were caught. They are weak on subtle ones: a single planted false sentence was caught 20–40% of the time, and truncation 12–18%, against our pre-registered target of 80%. Planted errors did lower mean correctness scores (by 0.6–1.2 points on the 5-point scale), but usually not below the success threshold. Even counting a reply as failed if *any* of the three judges failed it, only 19 of 40 planted errors were caught. **Absolute success rates are therefore upper bounds for every system.** Because subtle errors can be missed in any system's replies, they could hide differences between systems in either direction; this is the strongest argument for a human-expert gold set (Section 8).

#### 5.8.3 Bias checks

**Length.** Within explain and doubt turns, Spearman's ρ between reply length and judged quality was −0.15 and −0.12 for Gemma3-12B, −0.04 and 0.05 for Phi-4, and 0.25 and 0.03 for Llama3.1-8B. Only Llama3.1-8B shows a mild preference for longer explanations; the primary judge slightly favours shorter ones.

**System favouritism.** Relative to the mean of the other two judges, no judge rated F-MALF by more than 2.0 points higher or lower. The largest deviation was Llama3.1-8B's 13.5-point lower rating of the conventional MAS (Section 5.8.1).

#### 5.8.4 Fan-out without the synthesis cap

Turns that F-MALF answered successfully but a fan-out variant failed (primary judge), by failure type:

| Failure type | Fan-out, 180-word synthesis | Fan-out, no cap |
|---|---|---|
| Factual error introduced | 6 | 3 |
| Answer made wrong | 5 | 3 |
| Wrong next-topic recommendation | 1 | 2 |
| Verdict line lost/wrong | 3 | 0 |
| Factual error in feedback | 2 | 1 |
| Did not answer the question | 0 | 2 |
| Question malformed | 1 | 0 |
| **Total** | **18** | **11** |

Lifting the cap removed the lost VERDICT lines and some corrupted quiz answers (quiz success rose from 40% to 70%, grading from 82% to 96%), but the synthesiser still rewrote correct bank answers into wrong ones, introduced factual errors, and changed the mentor's recommendation. In both variants the fan-out fixed 5 turns that F-MALF got wrong. Its GPU time (4.25 s per turn) was 4.7× F-MALF's.

#### 5.8.5 Selective collaboration

| System | Success | Δ vs F-MALF [95% CI] | p | Explain | Δ vs single 30B [95% CI] | p | GPU-s / turn | Memory |
|---|---|---|---|---|---|---|---|---|
| F-MALF | 90.2% | — | — | 88% | −0.8 [−6.6, +4.9] | 1.00 | 0.90 | 4.1 GB |
| F-MALF + verifier | 89.3% | −0.8 [−4.1, +1.6] | 1.00 | 86% | −1.6 [−6.6, +3.3] | 0.75 | 1.25 | 4.1 GB |
| F-MALF + escalation | 91.8% | +1.6 [−1.6, +4.9] | 0.62 | 95% | +0.8 [−4.9, +6.6] | 1.00 | 1.68 | 22.1 GB |
| Single tutor (30B-A3B) | 91.0% | +0.8 [−4.9, +6.6] | 1.00 | 93% | — | — | 1.48 | 19.6 GB |

![Selective collaboration](../figures/plain/plain6_working_together.png)
*Figure 10. Selective collaboration against single dispatch and the single large tutor (primary judge; same-session timing).*

**The verifier added cost without quality.** It asked for changes to 23 of the 66 explain and doubt turns it checked (35%), but only 3 of those had failed in F-MALF; it caught 3 of F-MALF's 5 failures. Its revisions fixed 1 turn and broke 1. A 3B verifier is poorly calibrated as a critic of 3B drafts.

**Escalation reached large-model quality on explanations, at large-model cost.** Escalating the 23 flagged turns (19% of all turns) to Qwen3-30B-A3B lifted explain success from 88% to 95% (the single large tutor: 93%) and overall success to 91.8%, the joint highest under the primary judge and the highest under majority vote (94.3%). It fixed 3 turns and broke 1. None of these differences is statistically significant. The cost advantage disappears: holding both models resident needs 22.1 GB, and escalated turns pay for the 3B draft, the verifier and the large model, so GPU time (1.68 s per turn) exceeded the single large tutor's (1.48 s).

**Answer to the review question.** In our tests, neither selective form of collaboration significantly beat single-specialist dispatch. This does not rule out better-designed collaboration: a better-calibrated trigger, a verifier stronger than the drafter, or a large model shared remotely could change the balance (Section 8).

## 6. Discussion: why frugal wins

The results point to three design principles for cost-effective educational multi-agent systems.

1. **Use an LLM only where language generation adds value.** In F-MALF, 30% of turns need no LLM at all. The non-LLM components (bank, exact grader, BKT) were not merely cheaper than LLM alternatives; they were *better*. They scored 100% on quizzes and grading, and 83% vs 53–67% on mentoring decisions. Language models were reserved for the two roles that genuinely need them: explaining and resolving confusion.
2. **Activate only the specialists a request needs.** Collaboration has a price in compute and in coherence. Unconditional fan-out with a synthesiser was among the worst configurations on quality, with or without a synthesis word cap and under all three judges, while the configuration that called the fewest agents was among the best. Selective collaboration (a verifier, or escalation to a larger model) did not significantly improve on single dispatch in our tests.
3. **Spend model capacity where it is measurably needed.** The only task on which the large model was clearly better was open-ended explanation (93% vs 88%). This tells a designer exactly where escalation to a larger model would pay, instead of paying for a large model on every turn. Round 2 tested this directly: escalation raised explain success to 95% while calling the large model on 19% of turns, but keeping it resident cost 22.1 GB and the GPU time exceeded the large tutor's. Escalation pays only if the trigger is cheap and accurate, or the large model is shared.

**Practical impact.**

- **Hardware.** F-MALF's models fit in about 4 GB of memory. That is within the RAM of a typical 8 GB laptop, although we did not test on one. The 30B-A3B tutor's 19.6 GB requires a high-memory machine.
- **Data stays local.** Because everything runs locally, no student data leaves the device and there is no per-token fee.
- **Larger savings against dense baselines.** Against dense large models or metered cloud APIs, where per-token cost scales with total rather than active parameters, the savings would be larger than those measured here against an already-efficient MoE baseline.

## 7. Scope and threats to validity

- **Simulated and scripted learners.** The workload is realistic in form but scripted, and Experiment 4 uses a synthetic learner model. Claims about learning gains in real students require a controlled classroom study.
- **One course, one team.** We authored the dataset, routing rules and workload, so router accuracy (99.2% / 97.3%) is likely an upper bound. A held-out workload written by others is the right next test.
- **LLM-as-judge.** The judge is reference-grounded, cross-checked against a second model family and debugged, but remains an approximation of expert human rating. Round 2 showed that system-level conclusions are stable across three judges, but item-level agreement is only fair to moderate (Cohen's κ 0.29–0.50), and all three judges missed most single planted false sentences (20–40% caught) and truncations. Absolute success rates are upper bounds for every system, and subtle errors could hide differences between systems in either direction. No human-expert labels were collected.
- **One run per system.** Each system ran once at temperature 0 with a fixed seed. Confidence intervals reflect variation across turns, not across seeds or prompt variants. F-MALF is deterministic (two reruns reproduced all 122 responses), but Qwen3-30B-A3B under Ollama is not fully so; its reruns scored 91.0% (single tutor) and 92.6% (conventional MAS) against 91.0% and 91.8%.
- **Timing depends on the machine's state.** GPU time for identical F-MALF outputs differed 2.3× between sessions. We report same-session timings; tokens and FLOP estimates are unaffected.
- **Compute, not energy.** GPU-seconds measure accelerator occupancy on Apple silicon, not energy at the wall, which would need root-level power monitoring.
- **Authoring cost.** F-MALF's perfect quiz and grading scores depend on a curated question bank and misconception catalogue. This is a one-off authoring cost, which LLMs can help draft offline, but it is real work.

## 8. Open questions and future work

1. **Do real students learn more?** A classroom A/B study of F-MALF against a large single tutor, with pre- and post-tests, retention measures and student-trust surveys.
2. **A human-expert gold set.** About 120 replies sampled across the four main systems and all task types, scored blind by two subject experts on the same rubric, with the stress-test items included. Report expert–expert and expert–judge agreement, check for bias towards any system, and recompute the main results on human labels. The stress test makes subtle errors the key target.
3. **Cheaper escalation.** Verifier-triggered escalation matched the large tutor on explanations but flagged 35% of explain and doubt turns, mostly correct ones, and needed both models resident. Open problems: a better-calibrated trigger (retrieval similarity, token-level confidence, or a stronger verifier), and a large model shared remotely by many classrooms so that its memory cost is amortised.
4. **Better-designed collaboration.** Test collaboration that is triggered only when needed and does not depend on a synthesiser: sequential hand-offs with a verifier stronger than the drafter, or a debate that ends in the specialist's own reply.
5. **Closing the explanation gap with the small model.** Ablate the "example or analogy" instruction, add a notes-grounded self-check, and evaluate 7B-class Teacher models to map the cost-quality curve. All of these should be tested on held-out questions.
6. **Evidence-aware sequencing.** Adaptive item selection, more items on foundational concepts, and skipping only when the probability of mastery is high *and* backed by several observations. The question is whether a mentor designed this way can beat the prerequisite-ordered syllabus on novices.
7. **Serving at scale.** Repeat Experiment 5 on a dedicated inference server with controlled prefix caching, many repeats and hundreds of concurrent students. Also investigate the 3B model's latency tail.
8. **Generalisation.** Other subjects, other languages, and question banks and workloads authored by independent teachers. Replace hand-written routing rules with a small learned classifier.
9. **Energy and money per student.** Measure energy directly and translate GPU-seconds into cost per student per term on representative school hardware.

## 9. Conclusion

We asked whether a team of small, resource-efficient agents could deliver the learning-task quality of a centralised large model at a fraction of its cost. On this benchmark the answer is **yes**. F-MALF matched the success rate of a 30B-class single tutor and of a six-call multi-agent system within statistical noise (90.2% against 91.0% and 91.8%), and the parity held under three independent LLM judges and their majority vote. It did so with a fifth of the memory, 39% less GPU time than the single tutor and about 7% of the GPU time of the multi-agent system, on hardware a school could own.

The savings did not come from small LLMs collaborating with each other. They came from **using LLMs for less**:

- only the specialist a request needs, instead of every specialist on every turn;
- a question bank instead of question generation;
- an exact grader instead of a model judging whether "3" equals "3";
- a three-decade-old Bayesian model, rather than a 30-billion-parameter one, for tracking what a student knows.

Each of these choices was shown by ablation or controlled comparison to *improve* quality as well as reduce cost. Collaboration between agents, by contrast, had to earn its place and did not: unconditional fan-out lowered quality, and neither a verifier nor verifier-triggered escalation significantly improved on single dispatch. The large model's one clear advantage, open-ended explanation (93% against 88%), marks where extra capacity is worth paying for.

These findings come from scripted and simulated learners on a single course, scored by LLM judges that reliably catch plainly wrong answers but miss most subtle errors (Section 7). Absolute success rates should therefore be read as upper bounds for every system. The questions that matter most next (Section 8) are whether real students learn more, whether human experts agree with the judges, and whether escalation can be made cheap enough to close the explanation gap without the large model's memory cost.

The broader lesson for multi-agent systems in education is that **every agent should have to justify its cost in learning outcomes**, and the cheapest adequate component is often the best one.

## Acknowledgements

This work grew out of a Frugal AI internship / consultancy engagement with the Commonwealth of Learning (COL). We are grateful to the COL team for their steady guidance, which shaped both how we built the system and how we report it.

## AI usage disclosure

We used generative AI tools (Anthropic Claude, via Claude Code) to help with this report: fixing code errors during the study, polishing the prose, and checking numbers against raw run logs. Designing the experiments, running them on our hardware, choosing the evaluation protocol and drawing the conclusions were our own work, and we take full responsibility for every word here. The LLM judges used to score answer quality are part of the method and are described in Sections 4.4 and 5.8.

---

## Reproducibility

All code, data, prompts, raw per-turn logs, judge outputs and analysis scripts are in the companion repository: https://github.com/sachinsingh2156/collaborative-ai-tutor

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama pull qwen2.5:1.5b qwen2.5:3b nomic-embed-text qwen3:30b-a3b gemma3:12b llama3.1:8b phi4
.venv/bin/python data/build_data.py
./experiments/run_main.sh                       # Experiments 1–3 + judging (~3–4 h on an M4 Pro)
.venv/bin/python experiments/exp4_personalization.py
.venv/bin/python experiments/exp5_scalability.py
.venv/bin/python experiments/analyze.py
./experiments/run_round2.sh                     # round 2: variants, judge panel, stress test
./experiments/run_round2b.sh                    # round 2: same-session timing block
./experiments/run_round2d.sh                    # round 2: same-session timing for the remaining ablations
.venv/bin/python experiments/round2_analyze.py
```

Round-2 inputs and outputs are in `results/round2/` (pre-registration, panel judgements, stress-test items and scores, summary).

| Path | Contents |
|---|---|
| `data/build_data.py` | Course dataset and 122-turn workload generator |
| `fmalf/` | Router, knowledge layer (retriever, cache, grader), BKT, agent prompts, systems and ablations, Ollama client with per-call accounting |
| `experiments/` | Workload runner, judge, Experiments 4–5, analysis and figure scripts |
| `results/` | Raw per-turn logs, judged scores, summary tables, experiment JSON files |
| `figures/` | All figures in this report |

**Models:** Qwen2.5-1.5B and Qwen2.5-3B (Teacher, Doubt-Solver, free-text grading), Qwen3-30B-A3B (baselines), nomic-embed-text (retrieval, routing, cache), Gemma3-12B (primary judge), Llama3.1-8B and Phi-4 14B (panel judges). All were served through Ollama on an Apple M4 Pro with 64 GB of memory.

## References

[1] B. S. Bloom, “The 2 sigma problem: The search for methods of group instruction as effective as one-to-one tutoring,” *Educational Researcher*, vol. 13, no. 6, pp. 4–16, 1984, doi: 10.3102/0013189X013006004.

[2] K. VanLehn, “The relative effectiveness of human tutoring, intelligent tutoring systems, and other tutoring systems,” *Educational Psychologist*, vol. 46, no. 4, pp. 197–221, 2011, doi: 10.1080/00461520.2011.611369.

[3] T. Wang *et al.*, “LLM-powered multi-agent framework for goal-oriented learning in intelligent tutoring system,” in *Companion Proc. ACM Web Conf. 2025 (WWW '25), Industry Track*, 2025, arXiv:2501.15749.

[4] J. David and S. Ghosh, “IntelliCode: A multi-agent LLM tutoring system with centralized learner modeling,” in *Proc. 19th Conf. Eur. Chapter Assoc. Comput. Linguistics: Syst. Demonstrations (EACL 2026)*, 2026, pp. 129–138.

[5] M. Cemri *et al.*, “Why do multi-agent LLM systems fail?,” in *Advances in Neural Information Processing Systems 38 (NeurIPS 2025), Datasets and Benchmarks Track*, 2025.

[6] M. Wooldridge and N. R. Jennings, “Intelligent agents: Theory and practice,” *The Knowledge Engineering Review*, vol. 10, no. 2, pp. 115–152, 1995, doi: 10.1017/S0269888900008122.

[7] P. Belcak *et al.*, “Small language models are the future of agentic AI,” 2025, arXiv:2506.02153.

[8] L. Chen, M. Zaharia, and J. Zou, “FrugalGPT: How to use large language models while reducing cost and improving performance,” *Transactions on Machine Learning Research*, 2024.

[9] I. Ong *et al.*, “RouteLLM: Learning to route LLMs from preference data,” in *Proc. Int. Conf. Learning Representations (ICLR)*, 2025.

[10] F. Bang, “GPTCache: An open-source semantic cache for LLM applications enabling faster answers and cost savings,” in *Proc. 3rd Workshop for Natural Language Processing Open Source Software (NLP-OSS 2023)*, 2023, pp. 212–218, doi: 10.18653/v1/2023.nlposs-1.24.

[11] P. Lewis *et al.*, “Retrieval-augmented generation for knowledge-intensive NLP tasks,” in *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*, 2020, pp. 9459–9474.

[12] A. T. Corbett and J. R. Anderson, “Knowledge tracing: Modeling the acquisition of procedural knowledge,” *User Modeling and User-Adapted Interaction*, vol. 4, no. 4, pp. 253–278, 1994, doi: 10.1007/BF01099821.

[13] L. Zheng *et al.*, “Judging LLM-as-a-judge with MT-Bench and Chatbot Arena,” in *Advances in Neural Information Processing Systems 36 (NeurIPS 2023), Datasets and Benchmarks Track*, 2023.

[14] A. Yang *et al.*, “Qwen2.5 technical report,” 2024, arXiv:2412.15115.

[15] Z. Nussbaum, J. X. Morris, B. Duderstadt, and A. Mulyar, “Nomic Embed: Training a reproducible long context text embedder,” *Transactions on Machine Learning Research*, 2025.

[16] A. Yang *et al.*, “Qwen3 technical report,” 2025, arXiv:2505.09388.

[17] Gemma Team, “Gemma 3 technical report,” 2025, arXiv:2503.19786.

[18] A. Grattafiori *et al.*, “The Llama 3 herd of models,” 2024, arXiv:2407.21783.

[19] M. Abdin *et al.*, “Phi-4 technical report,” 2024, arXiv:2412.08905.

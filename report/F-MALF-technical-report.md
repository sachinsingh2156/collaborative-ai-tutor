# F-MALF: Frugal Multi-Agent Tutoring at a Fraction of the Compute

*Technical report. A tutoring system built from two small language models, an answer key and a Bayesian student model matched the learning-task success of a 30-billion-parameter tutor, using a fifth of the memory and a third less GPU time, on a single laptop.*

Sachin Singh, Indian Institute of Technology Jodhpur

---

## Abstract

Large language models (LLMs) make conversational tutoring easy to build but expensive to run: every student turn costs GPU time or API fees, and capable models need hardware that many institutions do not have. We ask whether a team of small, cheaply orchestrated agents can deliver the same learning-task quality at a fraction of that cost. We present **F-MALF** (Frugal Multi-Agent Learning Framework), in which a coordinator that uses no LLM routes every student turn to exactly one specialist. Two specialists run a 3B-parameter model; the other two use no LLM at all: a question bank with an exact-match grader, and a Bayesian Knowledge Tracing (BKT) mentor.

On a labelled workload of 122 student turns from a Deep Learning course, F-MALF completed **90.2%** of learning tasks successfully, statistically indistinguishable from a single tutor on Qwen3-30B-A3B (**91.0%**, exact McNemar p = 1.0) and a conventional six-call multi-agent system on the same model (**91.8%**, p = 0.73). It did so with **79% less memory** (4.1 GB vs 19.6 GB), **32% less GPU time**, **59% fewer FLOPs** and **52% fewer tokens** than the single large tutor, and **89% less GPU time** than the conventional multi-agent system. Its median response time was 1.6 s, against 3.0 s and 18.0 s.

Ablations show that the frugal design choices *are* the quality: removing selective activation, heterogeneous allocation or retrieval each cost 6.6–10.7 points of success (p ≤ 0.02). In a simulated tutoring study, the zero-compute BKT mentor outperformed LLM mentors on both diagnosis and sequencing (+4.1 to +4.4 points of mastery gain, 95% CI excluding zero), while a prerequisite-ordered syllabus, also zero-compute, did best of all. The consistent lesson is that **the largest savings come from using LLMs only where they add something.** All experiments ran locally on one Apple M4 Pro laptop through Ollama.

---

## Key results at a glance

| Result | Evidence |
|---|---|
| Quality parity with a 30B-class tutor | 90.2% vs 91.0% success; disagreement on 11 of 122 turns, split 5–6; McNemar p = 1.0 |
| A fifth of the memory | 4.1 GB vs 19.6 GB resident |
| Less compute per turn | 2.09 vs 3.10 GPU-s (−32%); 1,428 vs 3,477 GFLOPs (−59%); 266 vs 551 tokens (−52%) |
| Cheapest cost per successful task among high-quality systems | 2.32 GPU-s vs 3.40 (single 30B-A3B) and 19.99 (conventional MAS) |
| Faster typical response | median latency 1.6 s vs 3.0 s (single) and 18.0 s (MAS) |
| 30% of turns need no LLM at all | 36 of 122 turns served by the router, bank, grader, BKT or cache |
| Every frugal mechanism is load-bearing | removing selective activation, heterogeneity or RAG costs 10.7, 10.7 and 6.6 points (p = 0.011, 0.001, 0.022) |
| Zero-compute mentoring beats LLM mentoring | BKT next-concept accuracy 83% vs 53–67%; +4.1 to +4.4 points mastery gain over LLM mentors |
| Perfect structured tasks | 100% on quizzes (10/10) and answer grading (28/28) |

---

## 1. Introduction

One-to-one tutoring is among the most effective interventions in education. Bloom (1984) framed the "2 sigma problem" of matching it with group instruction, and VanLehn's (2011) meta-analysis estimated human tutoring at d ≈ 0.79, with step-based intelligent tutoring systems close behind at d ≈ 0.76. LLMs appear to put a capable tutor within everyone's reach, but they move the bottleneck from expertise to compute. A capable model needs a data-centre GPU or a metered API; every student turn consumes tokens; and student data often leaves the institution. For a college in a low-resource setting, or any institution serving thousands of learners, **the cost per student interaction is the binding constraint.**

Multi-agent designs, in which specialised agents play the roles of teacher, assessor and mentor, are a natural fit for tutoring, and recent systems adopt them (Wang et al., 2025; David & Ghosh, 2026). But the obvious implementation, one large-model call per agent per turn, multiplies cost by the number of agents and introduces coordination failures (Cemri et al., 2025). The cost side of multi-agent tutoring has received far less attention than its capabilities.

**Research question.** Can multiple small, resource-efficient agents collaborate to deliver high-quality personalised learning at a fraction of the computational cost of a centralised LLM?

**Contributions.**

1. **F-MALF**, a frugal multi-agent tutoring architecture that combines a zero-LLM router, selective activation (exactly one specialist per turn), heterogeneous model allocation, retrieval-augmented generation (RAG), a semantic cache, and non-LLM specialists for assessment and mentoring.
2. **A cost-aware evaluation protocol** that reports learning-task success alongside GPU-seconds, tokens, a FLOP estimate, resident memory, latency and cost per successful task, with paired significance tests.
3. **Evidence of quality parity at a fraction of the cost** against both a single large-model tutor and a conventional multi-agent system on that model.
4. **Ablations showing which frugal mechanisms carry quality**, and evidence that adding agents can *reduce* quality.
5. **A controlled personalisation study** showing that a classical, zero-compute student model outperforms LLM mentors, and that sequencing quality is bounded by diagnostic evidence.

## 2. Background

**Multi-agent systems.** Wooldridge and Jennings (1995) characterise agents as autonomous, reactive, proactive and socially able; a multi-agent system (MAS) is a group of such agents working on a shared problem. In LLM practice an agent is usually a model with a role prompt, tools and memory. Cemri et al. (2025) catalogue how multi-agent LLM systems fail, grouping 14 failure modes into system-design and specification issues, inter-agent misalignment, and task verification.

**Frugal LLM systems.** Small language models are argued to be sufficient and more economical for most agentic sub-tasks (Belcak et al., 2025). Routing and cascades send each query to the cheapest adequate model: FrugalGPT matched the best individual model at up to 98% lower cost (Chen, Zaharia & Zou, 2024), and RouteLLM reduced cost by more than 2× without quality loss (Ong et al., 2025). Semantic caching reuses answers to near-duplicate queries (Bang, 2023), and RAG lets a model consult documents rather than rely on memorised knowledge (Lewis et al., 2020).

**Knowledge tracing.** BKT (Corbett & Anderson, 1994) maintains a per-skill probability of mastery, updated by Bayes' rule after each observed answer with guess and slip parameters. It is cheap, interpretable and long established in intelligent tutoring systems.

**LLM-as-judge.** Strong LLMs can approximate human preference judgements but show biases, including a preference for their own outputs (Zheng et al., 2023). We use a judge from a different model family to every system under test and cross-check it with a second judge.

## 3. The F-MALF architecture

![F-MALF architecture](../figures/fig0_architecture.png)
*Figure 1. F-MALF. Blue components are deterministic or classical machine learning; orange components are small LLMs. Exactly one specialist runs per student turn.*

### 3.1 Coordinator (no LLM)

The coordinator classifies each turn into one of five intents (*explain*, *doubt*, *quiz*, *evaluate*, *what-next*) using ordered regular-expression rules, defaulting to *explain*. It identifies the concept with a most-specific-first keyword map over the eight concepts, falling back to the concept of the nearest course-note embedding. When the session already knows which quiz item a student is answering, the concept comes from that item. On the workload, the router classified **121 of 122 intents (99.2%)** and **107 of 110 concepts (97.3%)** correctly, at zero LLM cost.

### 3.2 Teacher and Doubt-Solver (Qwen2.5-3B)

Both agents share Qwen2.5-3B (Qwen Team, 2024) and differ only in their system prompts. Each receives the top-3 course-note chunks retrieved for the student's message. The Doubt-Solver's prompt also lists the catalogued misconceptions for the routed concept, so it can name and correct the specific mistaken belief.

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

- **Course notes** for retrieval, embedded with `nomic-embed-text` (137M parameters; Nussbaum et al., 2025) using the model's `search_document:` and `search_query:` prefixes. The index of 32 chunks builds once, in 0.41 s.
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
| **Single tutor (30B-A3B)** | One do-everything prompt with the same top-3 RAG context | Qwen3-30B-A3B (30.5B total, 3.3B active; Qwen Team, 2025) | 1 |
| **Conventional MAS (30B-A3B)** | LLM coordinator → Teacher, Doubt-Solver, Assessment and Mentor all called → LLM synthesiser | Qwen3-30B-A3B for all six roles | 6 |
| **Single tutor (3B)** | As the single tutor, on the small model | Qwen2.5-3B | 1 |
| **F-MALF** | Section 3 | Qwen2.5-3B, Qwen2.5-1.5B, nomic-embed-text | 0.70 (mean) |

**Ablations** each switch off one F-MALF mechanism:

- **Without semantic cache.**
- **Without RAG**: no notes in agent prompts. Embeddings are still computed for routing.
- **Without heterogeneity**: Qwen2.5-3B generates and grades all assessments and acts as the Mentor.
- **Without selective activation**: every specialist runs on every turn and a 3B synthesiser merges their outputs.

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

**Judge.** The primary judge is Gemma3-12B (Gemma Team, 2025). It is from a different model family than every system under test, grounded in the reference notes for the turn's concept, blind to system identity, and asked for JSON scores. The secondary judge, Llama3.1-8B (Grattafiori et al., 2024), re-scored the first 40 explain/doubt turns of each of the four main systems (160 items).

**Compute and resource metrics:**

- **GPU-seconds per turn:** the sum over all model calls in the turn of Ollama's `total_duration − load_duration`, i.e. occupancy excluding model loading.
- **Tokens per turn:** prompt plus generated tokens.
- **FLOP estimate:** 2 × active parameters × tokens, using 3.3B active parameters for Qwen3-30B-A3B.
- **Resident memory:** the models' memory footprint as reported by Ollama.
- **Latency:** end-to-end per turn, as median (p50) and 95th percentile (p95).
- **Wall-clock time** to serve the whole workload.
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
| Single tutor (30B-A3B) | 91.0% [86, 96] | **0.896** | 0.8% | 3.10 [2.94, 3.26] | 551 | 3,477 | 19.6 GB | 3.40 | 1.00 |
| Conventional MAS (30B-A3B) | **91.8%** [87, 96] | 0.857 | **0.0%** | 18.35 [17.16, 19.68] | 3,818 | 25,041 | 19.6 GB | 19.99 | 0.16 |
| Single tutor (3B) | 86.9% [80, 93] | 0.837 | 3.3% | **1.99** [1.83, 2.17] | 540 | 3,193 | **2.8 GB** | **2.29** | 1.46 |
| **F-MALF** | 90.2% [84, 95] | 0.884 | **0.0%** | 2.09 [1.69, 2.55] | **266** | **1,428** | 4.1 GB | 2.32 | **1.46** |

![Quality vs compute](../figures/fig1_cost_quality.png)
*Figure 2. Success rate against GPU compute per turn (log scale). F-MALF sits beside the large single tutor in success at about two-thirds of its compute.*

**Paired comparisons with F-MALF** (122 turns):

| Comparison | Both succeed | F-MALF only | Other only | Neither | Δ success (F-MALF − other) [95% CI] | McNemar p |
|---|---|---|---|---|---|---|
| vs single tutor (30B-A3B) | 105 | 5 | 6 | 6 | −0.8 [−6.6, +4.9] | 1.00 |
| vs conventional MAS (30B-A3B) | 107 | 3 | 5 | 7 | −1.6 [−6.6, +2.5] | 0.73 |
| vs single tutor (3B) | 100 | 10 | 6 | 6 | +3.3 [−3.3, +9.8] | 0.45 |

**Findings:**

1. **Quality parity.** F-MALF is statistically indistinguishable from both large-model systems. The two systems agree on 111 of 122 turns, and the differences are balanced (5 vs 6). F-MALF also matches the conventional MAS on factual-error rate (0%).
2. **A fraction of the resources.** Against the single 30B-A3B tutor, F-MALF uses 79% less memory, 32% less GPU time, 59% fewer FLOPs and 52% fewer tokens. Against the conventional MAS, it uses 89% less GPU time and 93% fewer tokens.
3. **The best cost per success among high-quality systems.** F-MALF's 2.32 GPU-s per successful task is 32% below the single large tutor (3.40) and 88% below the conventional MAS (19.99). Only the single 3B tutor is marginally cheaper (2.29), at 3.3 points lower success and the highest factual-error rate of the main systems (3.3%).
4. **Six calls per turn bought almost nothing.** The conventional MAS spent 5.9× the compute of the single large tutor for +0.8 points of success. Its synthesiser produced the most technically correct answers (mean correctness 4.97/5 on explain and doubt turns) but they were judged less clear (4.32 vs 4.64) and less pedagogical (4.08 vs 4.40), which lowered its judged quality.

**A note on the baseline.** Qwen3-30B-A3B is a mixture-of-experts (MoE) model that activates about 3.3B of its 30.5B parameters per token, so its per-token compute is already close to a dense 3B model. This is why the memory saving (79%) is much larger than the GPU-time saving (32%), and it makes our compute comparison conservative. Against a *dense* 30B model, the FLOP estimate per token would be roughly nine times higher; we did not measure that case.

### 5.2 Full resource comparison

| System | LLM calls / turn | Turns with no LLM call | Tokens / turn | GFLOPs / turn | GPU-s / turn | Latency p50 | Latency p95 | Wall time, 122 turns | Memory |
|---|---|---|---|---|---|---|---|---|---|
| Single tutor (30B-A3B) | 1.00 | 0% | 551 | 3,477 | 3.10 | 2.97 s | **4.51 s** | 6.3 min | 19.6 GB |
| Conventional MAS (30B-A3B) | 6.00 | 0% | 3,818 | 25,041 | 18.35 | 18.05 s | 30.07 s | 37.4 min | 19.6 GB |
| Single tutor (3B) | 1.00 | 0% | 540 | 3,193 | 1.99 | 1.77 s | 3.25 s | 4.1 min | **2.8 GB** |
| **F-MALF** | **0.70** | **29.5%** | **266** | **1,428** | 2.09 | **1.57 s** | 6.26 s | 4.3 min | 4.1 GB |
| F-MALF without cache | 0.75 | 24.6% | 282 | 1,528 | 2.28 | 1.75 s | 6.92 s | 4.7 min | 4.1 GB |
| F-MALF without RAG | 0.70 | 29.5% | 173 | 874 | 1.52 | 1.22 s | 4.14 s | 3.1 min | 4.1 GB |
| F-MALF without heterogeneity | 0.95 | 4.9% | 444 | 2,596 | 2.22 | 2.08 s | 4.17 s | 4.5 min | 2.8 GB |
| F-MALF without selective activation | 3.02 | 4.9% | 1,471 | 8,874 | 7.35 | 7.47 s | 11.03 s | 15.0 min | 4.1 GB |

![Memory footprint](../figures/fig5_memory.png)
*Figure 3. Resident model memory needed to host each tutor.*

F-MALF has the lowest median latency of the main systems, 1.6 s against 3.0 s for the single large tutor. Its 95th-percentile latency (6.3 s) is higher than the single large tutor's (4.5 s). The slowest F-MALF turns were all explanation or doubt responses from the 3B model, each a single LLM call. In five of the seven slowest, the model generated at 11–23 tokens per second against its median of 46, which points to transient slowdowns on the shared laptop. The other two were long answers that reached the 350-token output cap. These slowdowns are also counted in F-MALF's GPU-seconds, so its compute figures are, if anything, conservative. Reducing this tail is listed as future work.

![Cost per successful task](../figures/fig2_cost_per_success.png)
*Figure 4. GPU-seconds per successful learning task.*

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
| **F-MALF** | **90.2%** | — | — | 2.09 | 0.70 | **0.0%** |
| Without semantic cache | 89.3% | −0.8 [−2.5, 0.0] | 1.00 | 2.28 | 0.75 | 0.0% |
| Without RAG | 83.6% | −6.6 [−11.5, −1.6] | **0.022** | **1.52** | 0.70 | 4.1% |
| Without heterogeneity (all 3B) | 79.5% | −10.7 [−16.4, −4.9] | **0.001** | 2.22 | 0.95 | 4.1% |
| Without selective activation | 79.5% | −10.7 [−18.0, −3.3] | **0.011** | 7.35 | 3.02 | 6.6% |

![Collaboration overhead](../figures/fig4_collaboration_overhead.png)
*Figure 6. LLM calls per turn against judged quality. More calls did not produce better tutoring.*

- **Selective activation is the single most valuable mechanism.** Running every specialist and merging their outputs cost 3.5× more GPU time and 10.7 points of success (p = 0.011). The synthesiser had to reconcile an explanation, a misconception correction and an unrequested quiz. It broke required output formats (quiz success fell to 40%, with only 5 of 10 stated answers correct) and sometimes merged contradictory claims (factual-error rate 6.6% vs 0%). This is the inter-agent misalignment failure described by Cemri et al. (2025), reproduced at small scale. **More agents is not better; the right agent is.**
- **Heterogeneous allocation is worth 10.7 points** (p = 0.001). When the 3B model also generated and graded assessments and acted as Mentor, verdict accuracy on grading fell from 28/28 to 22/28 and what-next accuracy from 42% to 8%. **The cheapest adequate component is often the best one**: an answer key beats a language model at checking whether a student wrote "3".
- **RAG is worth 6.6 points** (p = 0.022) for 0.57 GPU-s per turn. Without the notes, the 3B model's explanations drift and factual errors rise from 0% to 4.1%.
- **The semantic cache is a free saving.** It reduced GPU time by 8% with no quality cost: all 6 cache hits were judged successful, every hit was a genuine paraphrase, and no unrelated question crossed the threshold. At the conservative 0.90 threshold it caught 6 of the 20 paraphrases, and its value grows with the number of students asking the same questions.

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

The secondary judge, from another model family, rated F-MALF within 2.5 points of the large single tutor, consistent with the primary result. During the study we found and fixed **two judge defects**, then re-scored every system with the corrected prompts:

1. The judge flagged a "factual error" whenever the *student's* answer was wrong. Fixed by asking only about errors in the tutor's own feedback.
2. The judge made arithmetic mistakes when checking quiz answers. Fixed by having it solve the question step by step before scoring.

Residual judge noise remains. In one F-MALF reply the tutor briefly concedes that the sigmoid derivative "can indeed be as large as 1" before correctly giving its maximum as 0.25, and the judge still awarded full correctness. **An LLM judge is a measuring instrument and must be calibrated like one**: grounded in references, cross-checked, and audited by reading individual judgements.

## 6. Discussion: why frugal wins

The results point to three design principles for cost-effective educational multi-agent systems.

1. **Use an LLM only where language generation adds value.** In F-MALF, 30% of turns need no LLM at all. The non-LLM components (bank, exact grader, BKT) were not merely cheaper than LLM alternatives; they were *better*. They scored 100% on quizzes and grading, and 83% vs 53–67% on mentoring decisions. Language models were reserved for the two roles that genuinely need them: explaining and resolving confusion.
2. **Activate one specialist, not all of them.** Collaboration has a price in compute and in coherence. The configuration that called the most agents was among the worst on quality, and the one that called the fewest was among the best.
3. **Spend model capacity where it is measurably needed.** The only task on which the large model was clearly better was open-ended explanation (93% vs 88%). This tells a designer exactly where escalation to a larger model would pay, instead of paying for a large model on every turn.

**Practical impact.**

- **Hardware.** F-MALF's models fit in about 4 GB of memory. That is within the RAM of a typical 8 GB laptop, although we did not test on one. The 30B-A3B tutor's 19.6 GB requires a high-memory machine.
- **Data stays local.** Because everything runs locally, no student data leaves the device and there is no per-token fee.
- **Larger savings against dense baselines.** Against dense large models or metered cloud APIs, where per-token cost scales with total rather than active parameters, the savings would be larger than those measured here against an already-efficient MoE baseline.

## 7. Scope and threats to validity

- **Simulated and scripted learners.** The workload is realistic in form but scripted, and Experiment 4 uses a synthetic learner model. Claims about learning gains in real students require a controlled classroom study.
- **One course, one team.** We authored the dataset, routing rules and workload, so router accuracy (99.2% / 97.3%) is likely an upper bound. A held-out workload written by others is the right next test.
- **LLM-as-judge.** The judge is reference-grounded, cross-checked against a second model family and debugged, but remains an approximation of expert human rating.
- **One run per system.** Each system ran once at temperature 0 with a fixed seed. Confidence intervals reflect variation across turns, not across seeds or prompt variants.
- **Compute, not energy.** GPU-seconds measure accelerator occupancy on Apple silicon, not energy at the wall, which would need root-level power monitoring.
- **Authoring cost.** F-MALF's perfect quiz and grading scores depend on a curated question bank and misconception catalogue. This is a one-off authoring cost, which LLMs can help draft offline, but it is real work.

## 8. Open questions and future work

1. **Do real students learn more?** A classroom A/B study of F-MALF against a large single tutor, with pre- and post-tests, retention measures and student-trust surveys.
2. **Confidence-based escalation.** Route explanations to the 3B Teacher by default and escalate to a larger model only when retrieval similarity or a self-check signals low confidence. This is a FrugalGPT-style cascade for education. The target is to exceed the large tutor's quality while calling it on a small minority of turns.
3. **Closing the explanation gap with the small model.** Ablate the "example or analogy" instruction, add a notes-grounded self-check, and evaluate 7B-class Teacher models to map the cost-quality curve. All of these should be tested on held-out questions.
4. **Evidence-aware sequencing.** Adaptive item selection, more items on foundational concepts, and skipping only when the probability of mastery is high *and* backed by several observations. The question is whether a mentor designed this way can beat the prerequisite-ordered syllabus on novices.
5. **Serving at scale.** Repeat Experiment 5 on a dedicated inference server with controlled prefix caching, many repeats and hundreds of concurrent students. Also investigate the 3B model's latency tail.
6. **Generalisation.** Other subjects, other languages, and question banks and workloads authored by independent teachers. Replace hand-written routing rules with a small learned classifier.
7. **Energy and money per student.** Measure energy directly and translate GPU-seconds into cost per student per term on representative school hardware.

## 9. Conclusion

We asked whether a team of small agents could match a large model at a fraction of the cost. On this benchmark the answer is **yes**. F-MALF matched the success rate of a 30B-class single tutor and a six-call multi-agent system within statistical noise, while using a fifth of the memory, a third less GPU time than the single tutor and about a ninth of the GPU time of the multi-agent system. The savings did not come from small LLMs collaborating with each other. They came from **using LLMs for less**:

- one specialist per turn instead of all of them;
- a question bank instead of question generation;
- an exact grader instead of a model judging whether "3" equals "3";
- a three-decade-old Bayesian model, rather than a 30-billion-parameter one, for tracking what a student knows.

Each of these choices was shown by ablation or controlled comparison to *improve* quality as well as reduce cost. The broader lesson for multi-agent systems in education is that **every agent should have to justify its cost in learning outcomes**, and the cheapest adequate component is often the best one.

---

## Reproducibility

All code, data, prompts, raw per-turn logs, judge outputs and analysis scripts are in the companion repository: [GITHUB LINK]

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
ollama pull qwen2.5:1.5b qwen2.5:3b nomic-embed-text qwen3:30b-a3b gemma3:12b llama3.1:8b
.venv/bin/python data/build_data.py
./experiments/run_main.sh                       # Experiments 1–3 + judging (~3–4 h on an M4 Pro)
.venv/bin/python experiments/exp4_personalization.py
.venv/bin/python experiments/exp5_scalability.py
.venv/bin/python experiments/analyze.py
```

| Path | Contents |
|---|---|
| `data/build_data.py` | Course dataset and 122-turn workload generator |
| `fmalf/` | Router, knowledge layer (retriever, cache, grader), BKT, agent prompts, systems and ablations, Ollama client with per-call accounting |
| `experiments/` | Workload runner, judge, Experiments 4–5, analysis and figure scripts |
| `results/` | Raw per-turn logs, judged scores, summary tables, experiment JSON files |
| `figures/` | All figures in this report |

**Models:** Qwen2.5-1.5B and Qwen2.5-3B (Teacher, Doubt-Solver, free-text grading), Qwen3-30B-A3B (baselines), nomic-embed-text (retrieval, routing, cache), Gemma3-12B (primary judge) and Llama3.1-8B (secondary judge). All were served through Ollama on an Apple M4 Pro with 64 GB of memory.

## References

1. Bang, F. (2023). GPTCache: An open-source semantic cache for LLM applications enabling faster answers and cost savings. In *Proceedings of the 3rd Workshop for Natural Language Processing Open Source Software (NLP-OSS 2023)* (pp. 212–218). Association for Computational Linguistics. https://doi.org/10.18653/v1/2023.nlposs-1.24
2. Belcak, P., Heinrich, G., Diao, S., Fu, Y., Dong, X., Muralidharan, S., Lin, Y. C., & Molchanov, P. (2025). Small language models are the future of agentic AI. arXiv:2506.02153. https://arxiv.org/abs/2506.02153
3. Bloom, B. S. (1984). The 2 sigma problem: The search for methods of group instruction as effective as one-to-one tutoring. *Educational Researcher, 13*(6), 4–16. https://doi.org/10.3102/0013189X013006004
4. Cemri, M., Pan, M. Z., Yang, S., et al. (2025). Why do multi-agent LLM systems fail? In *Advances in Neural Information Processing Systems (NeurIPS 2025)*. arXiv:2503.13657. https://arxiv.org/abs/2503.13657
5. Chen, L., Zaharia, M., & Zou, J. (2024). FrugalGPT: How to use large language models while reducing cost and improving performance. *Transactions on Machine Learning Research*. arXiv:2305.05176. https://arxiv.org/abs/2305.05176
6. Corbett, A. T., & Anderson, J. R. (1994). Knowledge tracing: Modeling the acquisition of procedural knowledge. *User Modeling and User-Adapted Interaction, 4*(4), 253–278. https://doi.org/10.1007/BF01099821
7. David, J., & Ghosh, S. (2026). IntelliCode: A multi-agent LLM tutoring system with centralized learner modeling. In *Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics: System Demonstrations (EACL 2026)* (pp. 129–138). https://aclanthology.org/2026.eacl-demo.10 (arXiv:2512.18669)
8. Gemma Team, Google DeepMind (2025). Gemma 3 technical report. arXiv:2503.19786. https://arxiv.org/abs/2503.19786
9. Grattafiori, A., et al. (2024). The Llama 3 herd of models. arXiv:2407.21783. https://arxiv.org/abs/2407.21783
10. Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. In *Advances in Neural Information Processing Systems 33 (NeurIPS 2020)*. arXiv:2005.11401. https://arxiv.org/abs/2005.11401
11. Nussbaum, Z., Morris, J. X., Duderstadt, B., & Mulyar, A. (2025). Nomic Embed: Training a reproducible long context text embedder. *Transactions on Machine Learning Research*. arXiv:2402.01613. https://arxiv.org/abs/2402.01613
12. Ong, I., Almahairi, A., Wu, V., Chiang, W.-L., Wu, T., Gonzalez, J. E., Kadous, M. W., & Stoica, I. (2025). RouteLLM: Learning to route LLMs from preference data. In *International Conference on Learning Representations (ICLR 2025)*. arXiv:2406.18665. https://arxiv.org/abs/2406.18665
13. Qwen Team (2024). Qwen2.5 technical report. arXiv:2412.15115. https://arxiv.org/abs/2412.15115
14. Qwen Team (2025). Qwen3 technical report. arXiv:2505.09388. https://arxiv.org/abs/2505.09388
15. VanLehn, K. (2011). The relative effectiveness of human tutoring, intelligent tutoring systems, and other tutoring systems. *Educational Psychologist, 46*(4), 197–221. https://doi.org/10.1080/00461520.2011.611369
16. Wang, T., Zhan, Y., Lian, J., Hu, Z., Yuan, N. J., Zhang, Q., Xie, X., & Xiong, H. (2025). LLM-powered multi-agent framework for goal-oriented learning in intelligent tutoring system. In *Companion Proceedings of the ACM Web Conference 2025 (WWW '25), Industry Track*. arXiv:2501.15749. https://arxiv.org/abs/2501.15749
17. Wooldridge, M., & Jennings, N. R. (1995). Intelligent agents: Theory and practice. *The Knowledge Engineering Review, 10*(2), 115–152. https://doi.org/10.1017/S0269888900008122
18. Zheng, L., Chiang, W.-L., Sheng, Y., et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. In *Advances in Neural Information Processing Systems 36 (NeurIPS 2023), Datasets and Benchmarks Track*. arXiv:2306.05685. https://arxiv.org/abs/2306.05685

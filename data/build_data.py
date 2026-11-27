"""Builds the course-specific Deep Learning dataset used in all experiments.

Outputs (deterministic, seed=7):
  data/course.json    concepts, notes (RAG corpus), misconceptions, question bank
  data/workload.json  ~120 labelled student turns (intent, concept, ground truth)
"""
import json, random, pathlib

HERE = pathlib.Path(__file__).parent
rng = random.Random(7)

CONCEPTS = [
  {"id": "perceptron", "name": "Perceptrons and activation functions", "prereqs": [],
   "objective": "Compute a neuron's output and explain why non-linear activations are needed.",
   "notes": [
     "A perceptron (artificial neuron) computes a weighted sum of its inputs plus a bias, z = w·x + b, and passes z through an activation function to produce its output.",
     "Common activation functions: sigmoid maps to (0, 1); tanh maps to (-1, 1); ReLU(x) = max(0, x), so ReLU outputs 0 for every negative input and passes positive inputs unchanged.",
     "Non-linear activations are essential. Stacking linear layers without activations is mathematically equivalent to a single linear layer, so depth adds no expressive power. A single perceptron cannot solve XOR because XOR is not linearly separable.",
     "The bias term shifts the decision boundary away from the origin; without it every neuron's boundary must pass through the origin."],
   "misconceptions": {
     "m_bias_unneeded": "Ignores or forgets the bias term when computing z.",
     "m_relu_neg": "Believes ReLU passes negative values through (e.g. ReLU(-0.5) = -0.5).",
     "m_linear_stack": "Believes stacking linear layers without activations makes the model more expressive."}},
  {"id": "backprop", "name": "Backpropagation and gradient descent", "prereqs": ["perceptron"],
   "objective": "Apply a gradient-descent update and explain the chain rule's role in backprop.",
   "notes": [
     "Training minimises a loss L. Gradient descent updates each weight in the direction opposite to the gradient: w_new = w - learning_rate * dL/dw.",
     "Backpropagation computes dL/dw for every weight efficiently by applying the chain rule layer by layer, from the output back to the input, reusing intermediate derivatives.",
     "If the learning rate is too large the loss oscillates or diverges; the usual fix is to decrease the learning rate. Too small a learning rate makes training slow.",
     "The derivative of the sigmoid is s(x)(1 - s(x)), whose maximum is 0.25 at x = 0. Multiplying many such small derivatives causes vanishing gradients in deep sigmoid networks."],
   "misconceptions": {
     "m_gd_sign": "Moves weights in the same direction as the gradient (adds the gradient).",
     "m_lr_bigger_better": "Believes increasing the learning rate fixes a diverging or oscillating loss.",
     "m_sigmoid_deriv": "Believes the sigmoid derivative can reach 1."}},
  {"id": "conv", "name": "Convolution in CNNs", "prereqs": ["backprop"],
   "objective": "Compute convolution output sizes and parameter counts; explain parameter sharing.",
   "notes": [
     "A convolutional layer slides a small kernel (filter) over the input; at each position it multiplies element-wise and sums, producing one value of the output feature map.",
     "Output size along one dimension: floor((n + 2p - k) / s) + 1, where n is input size, k kernel size, p padding, s stride. Example: 5x5 input, 3x3 kernel, stride 1, no padding gives (5 - 3)/1 + 1 = 3, a 3x3 output.",
     "Parameter sharing: the same kernel weights are reused at every spatial position, so the number of parameters does not depend on image size. Parameters = k*k*C_in*C_out weights + C_out biases.",
     "Padding of p = (k-1)/2 with stride 1 ('same' padding) keeps the spatial size unchanged."],
   "misconceptions": {
     "m_out_nk": "Computes output size as n - k, forgetting the +1.",
     "m_out_stride": "Ignores the stride when computing output size.",
     "m_bias_forget": "Forgets the per-filter bias terms when counting parameters."}},
  {"id": "pooling", "name": "Pooling layers", "prereqs": ["conv"],
   "objective": "Compute pooling outputs and explain what pooling does and does not change.",
   "notes": [
     "Max pooling outputs the maximum value inside each window; average pooling outputs the mean. A 2x2 window with stride 2 halves height and width.",
     "Pooling layers have no learnable parameters; they apply a fixed operation.",
     "Pooling operates independently on each channel, so the number of channels is unchanged; only spatial dimensions shrink.",
     "Pooling reduces computation in later layers and gives a small amount of translation invariance."],
   "misconceptions": {
     "m_pool_avg": "Confuses max pooling with averaging.",
     "m_pool_params": "Believes pooling layers have learnable weights.",
     "m_pool_channels": "Believes pooling reduces the number of channels."}},
  {"id": "rnn", "name": "Recurrent neural networks", "prereqs": ["backprop"],
   "objective": "Explain recurrence, weight sharing across time and why vanilla RNNs struggle with long sequences.",
   "notes": [
     "A recurrent neural network keeps a hidden state: h_t = tanh(W_h h_{t-1} + W_x x_t + b). The same weights W_h, W_x, b are used at every time step.",
     "Because weights are shared across time, the number of parameters does not depend on sequence length.",
     "RNNs are trained with backpropagation through time (BPTT): the network is unrolled over the sequence and gradients flow backwards through every time step.",
     "Repeated multiplication by W_h during BPTT makes gradients vanish or explode over long sequences, so vanilla RNNs struggle to learn long-range dependencies."],
   "misconceptions": {
     "m_rnn_newweights": "Believes each time step has its own separate weights.",
     "m_rnn_longmem": "Believes vanilla RNNs easily capture long-range dependencies; misses vanishing gradients."}},
  {"id": "lstm", "name": "LSTM gating", "prereqs": ["rnn"],
   "objective": "Compute an LSTM cell-state update and interpret gate values.",
   "notes": [
     "An LSTM adds a cell state c_t controlled by gates. Forget gate f_t, input gate i_t and output gate o_t use the sigmoid, so gate values lie in (0, 1).",
     "Cell update: c_t = f_t * c_{t-1} + i_t * g_t, where g_t = tanh(...) is the candidate value. A forget gate of 1 keeps the previous cell state entirely; 0 erases it.",
     "The additive cell-state path lets gradients flow across many steps with little decay, which mitigates the vanishing-gradient problem of vanilla RNNs.",
     "The hidden state is h_t = o_t * tanh(c_t)."],
   "misconceptions": {
     "m_forget_inverse": "Believes a forget gate value of 1 means 'forget everything'.",
     "m_gate_relu": "Believes gates use ReLU or tanh and are unbounded or in (-1, 1)."}},
  {"id": "attention", "name": "Attention mechanism", "prereqs": ["rnn"],
   "objective": "Compute scaled dot-product attention quantities and explain Q, K, V.",
   "notes": [
     "Scaled dot-product attention: Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V. Queries are compared with keys; the resulting weights mix the values.",
     "For each query the attention weights come from a softmax, so they are non-negative and sum to 1 over all keys.",
     "Dividing by sqrt(d_k) (e.g. 8 when d_k = 64) keeps dot products from growing with dimension and saturating the softmax.",
     "In self-attention Q, K and V all come from the same sequence. The score matrix is n x n, so cost grows quadratically with sequence length: doubling n multiplies it by 4."],
   "misconceptions": {
     "m_attn_scale": "Scales by d_k instead of sqrt(d_k).",
     "m_attn_nosum": "Believes attention weights need not sum to 1.",
     "m_attn_linear_cost": "Believes self-attention cost grows linearly with sequence length."}},
  {"id": "transformer", "name": "Transformer architecture", "prereqs": ["attention"],
   "objective": "Explain multi-head attention dimensions, positional encoding, masking and residuals.",
   "notes": [
     "A Transformer layer combines multi-head self-attention and a position-wise feed-forward network, each wrapped with a residual connection and layer normalisation.",
     "Multi-head attention splits d_model across h heads: each head works in d_k = d_model / h dimensions (e.g. 512 / 8 = 64).",
     "Self-attention by itself is permutation-equivariant and has no notion of order, so Transformers add positional encodings to the token embeddings.",
     "Decoders use a causal mask so token t can attend only to tokens 1..t, never to future tokens. Residual connections ease gradient flow in deep stacks."],
   "misconceptions": {
     "m_tf_heads": "Believes every head operates on the full d_model dimensions.",
     "m_tf_order": "Believes Transformers know token order without positional encodings.",
     "m_tf_mask": "Believes decoder tokens can attend to future tokens."}},
]

# type: num (numeric, auto-graded), mcq (auto-graded), short (rubric-graded)
# distractors map misconception -> the wrong answer a student holding it would give
QUESTIONS = [
  ("q_per1", "perceptron", "num", "A neuron has weights [2, -1], bias 0.5 and input [1, 3]. What is the pre-activation z?", "-0.5", {"m_bias_unneeded": "-1"}),
  ("q_per2", "perceptron", "num", "What is ReLU(-0.5)?", "0", {"m_relu_neg": "-0.5"}),
  ("q_per3", "perceptron", "mcq", "Three stacked linear layers with no activation functions are equivalent to: (A) a single linear layer (B) a deeper, more expressive non-linear model", "A", {"m_linear_stack": "B"}),
  ("q_per4", "perceptron", "short", "Why do neural networks need non-linear activation functions?", "Without non-linearity, stacked layers collapse to one linear map, so the network can only model linear functions (e.g. cannot solve XOR).", {}),
  ("q_bp1", "backprop", "num", "A weight w = 1.0 has gradient dL/dw = 0.4. With learning rate 0.5, what is w after one gradient-descent step?", "0.8", {"m_gd_sign": "1.2"}),
  ("q_bp2", "backprop", "num", "What is the maximum value of the derivative of the sigmoid function?", "0.25", {"m_sigmoid_deriv": "1"}),
  ("q_bp3", "backprop", "mcq", "Your training loss oscillates and keeps growing. The most likely fix is to: (A) increase the learning rate (B) decrease the learning rate", "B", {"m_lr_bigger_better": "A"}),
  ("q_bp4", "backprop", "short", "Explain the role of the chain rule in backpropagation.", "The chain rule decomposes dL/dw into a product of local derivatives along the path from w to the loss, letting gradients be propagated backwards layer by layer and reused.", {}),
  ("q_cv1", "conv", "num", "A 5x5 image is convolved with a 3x3 filter, stride 1, no padding. What is the output width?", "3", {"m_out_nk": "2"}),
  ("q_cv2", "conv", "num", "A 32x32 input, 5x5 kernel, stride 1, padding 2. What is the output width?", "32", {"m_out_nk": "31"}),
  ("q_cv3", "conv", "num", "A 7x7 input, 3x3 kernel, stride 2, no padding. What is the output width?", "3", {"m_out_stride": "5", "m_out_nk": "2"}),
  ("q_cv4", "conv", "num", "A conv layer has 3 input channels and 16 filters of size 3x3, with biases. How many learnable parameters does it have?", "448", {"m_bias_forget": "432"}),
  ("q_cv5", "conv", "short", "What is parameter sharing in CNNs and why does it help?", "The same kernel weights are applied at every spatial position, so parameter count is independent of image size; this reduces parameters and gives translation-equivariant feature detection.", {}),
  ("q_pl1", "pooling", "num", "What does 2x2 max pooling output for the window [[1, 3], [2, 0]]?", "3", {"m_pool_avg": "1.5"}),
  ("q_pl2", "pooling", "num", "How many learnable parameters does a 2x2 max-pooling layer have?", "0", {"m_pool_params": "4"}),
  ("q_pl3", "pooling", "num", "A 16x16x8 feature map passes through 2x2 max pooling with stride 2. How many channels does the output have?", "8", {"m_pool_channels": "4"}),
  ("q_pl4", "pooling", "short", "Why do CNNs use pooling layers?", "To shrink spatial dimensions (less computation in later layers) and add some translation invariance, with no learnable parameters.", {}),
  ("q_rn1", "rnn", "mcq", "In a vanilla RNN, the weights used at time step 1 and time step 50 are: (A) the same (B) different", "A", {"m_rnn_newweights": "B"}),
  ("q_rn2", "rnn", "num", "An RNN is applied to sequences of length 100 instead of 10. By what factor does its number of parameters change?", "1", {"m_rnn_newweights": "10"}),
  ("q_rn3", "rnn", "mcq", "The main difficulty when training vanilla RNNs on long sequences is: (A) vanishing/exploding gradients (B) the model has too few parameters to store the sequence", "A", {"m_rnn_longmem": "B"}),
  ("q_rn4", "rnn", "short", "Explain backpropagation through time (BPTT).", "The RNN is unrolled across time steps into a deep feed-forward graph with shared weights; gradients are back-propagated through every step and summed for the shared weights.", {}),
  ("q_ls1", "lstm", "num", "An LSTM has c_{t-1} = 2, forget gate f = 0.9, input gate i = 1 and candidate g = 0.6. What is c_t?", "2.4", {"m_forget_inverse": "0.8"}),
  ("q_ls2", "lstm", "mcq", "A forget-gate value of 1.0 means the LSTM: (A) keeps the previous cell state entirely (B) erases the previous cell state", "A", {"m_forget_inverse": "B"}),
  ("q_ls3", "lstm", "mcq", "LSTM gate activations lie in the range: (A) (0, 1) (B) (-1, 1) (C) [0, infinity)", "A", {"m_gate_relu": "C"}),
  ("q_ls4", "lstm", "short", "Why do LSTMs suffer less from vanishing gradients than vanilla RNNs?", "The additive cell-state update c_t = f*c_{t-1} + i*g lets gradients pass through with multiplication by the forget gate only (near 1), instead of repeated multiplication by W_h and tanh derivatives.", {}),
  ("q_at1", "attention", "num", "In scaled dot-product attention with d_k = 64, QK^T is divided by what number?", "8", {"m_attn_scale": "64"}),
  ("q_at2", "attention", "mcq", "For a single query, the attention weights over all keys: (A) sum to 1 (B) can sum to any positive value depending on the number of keys", "A", {"m_attn_nosum": "B"}),
  ("q_at3", "attention", "num", "Sequence length doubles from 512 to 1024 tokens. By what factor does the self-attention score matrix grow?", "4", {"m_attn_linear_cost": "2"}),
  ("q_at4", "attention", "short", "What are queries, keys and values in attention?", "Queries represent what each position is looking for, keys what each position offers for matching, values the content mixed using softmax(QK^T/sqrt(d_k)) weights.", {}),
  ("q_tf1", "transformer", "num", "A Transformer has d_model = 512 and 8 attention heads. What is the dimension d_k of each head?", "64", {"m_tf_heads": "512"}),
  ("q_tf2", "transformer", "mcq", "Without positional encodings, a Transformer's self-attention: (A) has no information about token order (B) still knows token order from the attention weights", "A", {"m_tf_order": "B"}),
  ("q_tf3", "transformer", "mcq", "In a decoder with a causal mask, token 5 can attend to: (A) tokens 1 to 5 (B) all tokens in the sequence", "A", {"m_tf_mask": "B"}),
  ("q_tf4", "transformer", "short", "Why do Transformers use residual connections?", "Residuals add the sublayer input to its output, easing gradient flow and optimisation in deep stacks and preserving information.", {}),
]

# --- Workload: explain / doubt (with paraphrases for semantic-cache realism) ---
EXPLAIN = [
  ("perceptron", "Can you explain what a perceptron computes?", ["What exactly does a single perceptron calculate?"]),
  ("perceptron", "Explain the difference between sigmoid, tanh and ReLU.", ["How do sigmoid, tanh and ReLU activations differ?"]),
  ("perceptron", "I don't understand why neural networks need activation functions.", []),
  ("perceptron", "Explain what the bias term does in a neuron.", []),
  ("backprop", "Explain how gradient descent updates the weights.", ["How does gradient descent change a weight at each step?"]),
  ("backprop", "Can you explain backpropagation in simple terms?", ["Explain backprop to me simply, please."]),
  ("backprop", "Explain what the learning rate controls.", []),
  ("backprop", "Explain the vanishing gradient problem.", ["What is meant by vanishing gradients?"]),
  ("conv", "I don't understand how convolution works in a CNN.", ["Can you explain how the convolution operation works in CNNs?"]),
  ("conv", "Explain how to calculate the output size of a convolution layer.", ["How do I compute the output dimensions after a conv layer?"]),
  ("conv", "Explain what padding and stride do in convolution.", []),
  ("conv", "How are the parameters of a convolutional layer counted?", []),
  ("pooling", "Explain what max pooling does.", ["What does a max-pooling layer actually do?"]),
  ("pooling", "Explain the difference between max pooling and average pooling.", []),
  ("pooling", "Explain why CNNs use pooling.", []),
  ("rnn", "Explain how a recurrent neural network processes a sequence.", ["How does an RNN handle sequential input?"]),
  ("rnn", "Explain what the hidden state of an RNN is.", []),
  ("rnn", "Explain backpropagation through time.", []),
  ("lstm", "Explain the gates in an LSTM.", ["What do the forget, input and output gates of an LSTM do?"]),
  ("lstm", "Explain how the LSTM cell state is updated.", []),
  ("lstm", "Explain how LSTMs help with vanishing gradients.", []),
  ("attention", "Explain the attention mechanism.", ["Can you explain how attention works in neural networks?"]),
  ("attention", "Explain scaled dot-product attention.", []),
  ("attention", "Explain what self-attention is.", []),
  ("transformer", "Explain the Transformer architecture.", ["Give me an overview of how a Transformer is built."]),
  ("transformer", "Explain multi-head attention.", []),
  ("transformer", "Explain positional encoding in Transformers.", ["Why do Transformers need positional encodings?"]),
  ("transformer", "Explain the causal mask in a Transformer decoder.", []),
  ("conv", "What is the difference between a CNN and an RNN?", []),
  ("rnn", "What is the difference between an RNN and an LSTM?", []),
]
DOUBT = [
  ("perceptron", "m_relu_neg", "Isn't ReLU(-2) equal to -2? I thought ReLU just passes values through.", []),
  ("perceptron", "m_linear_stack", "Why can't I just stack lots of linear layers to get a more powerful model?", ["If I stack many linear layers, won't the model become more expressive?"]),
  ("perceptron", "m_bias_unneeded", "Do we even need the bias term? It seems unnecessary.", []),
  ("backprop", "m_gd_sign", "Shouldn't we add the gradient to the weight to reduce the loss?", ["Why do we subtract the gradient instead of adding it?"]),
  ("backprop", "m_lr_bigger_better", "My loss is exploding. Should I increase the learning rate to converge faster?", []),
  ("backprop", "m_sigmoid_deriv", "Why is the sigmoid derivative a problem if it can be as large as 1?", []),
  ("conv", "m_out_nk", "Why is the output of a 5x5 input with a 3x3 filter 3x3 and not 2x2?", ["I got 2x2 for a 5x5 image with a 3x3 kernel. Why is the answer 3x3?"]),
  ("conv", "m_out_stride", "Does the stride change the output size of a convolution?", []),
  ("conv", "m_bias_forget", "When counting conv parameters, do biases count too?", []),
  ("pooling", "m_pool_params", "How are the weights of a max-pooling layer learned?", ["What does a pooling layer learn during training?"]),
  ("pooling", "m_pool_avg", "Isn't max pooling just taking the average of the window?", []),
  ("pooling", "m_pool_channels", "Doesn't pooling also reduce the number of channels?", []),
  ("rnn", "m_rnn_newweights", "Does an RNN have different weights for every time step?", ["Are there separate weights at each time step in an RNN?"]),
  ("rnn", "m_rnn_longmem", "Why do vanilla RNNs struggle with long sentences if they keep a hidden state?", []),
  ("lstm", "m_forget_inverse", "If the forget gate is 1, does the LSTM forget everything?", ["Does a forget gate value of 1 erase the memory?"]),
  ("lstm", "m_gate_relu", "Do LSTM gates use ReLU activations?", []),
  ("attention", "m_attn_scale", "Why do we divide by sqrt(d_k) and not just d_k in attention?", []),
  ("attention", "m_attn_nosum", "Do attention weights have to sum to one?", []),
  ("attention", "m_attn_linear_cost", "If I double the sequence length, does attention cost just double?", ["Does self-attention cost grow linearly with sequence length?"]),
  ("transformer", "m_tf_heads", "Does each attention head use the full 512 dimensions of d_model?", []),
  ("transformer", "m_tf_order", "Why do Transformers need positional encodings if attention already sees all tokens?", []),
  ("transformer", "m_tf_mask", "Can a decoder token look at future tokens during training?", []),
]
QUIZ = [
  ("perceptron", "Give me a practice question on activation functions."),
  ("backprop", "Quiz me on gradient descent."),
  ("conv", "Give me a question about convolution output sizes."),
  ("conv", "Test me on CNN parameter counting."),
  ("pooling", "Give me a quick question on pooling layers."),
  ("rnn", "Quiz me on recurrent neural networks."),
  ("lstm", "Give me a practice problem on LSTM gates."),
  ("attention", "Test my understanding of attention."),
  ("transformer", "Give me a question about multi-head attention."),
  ("transformer", "Quiz me on Transformers."),
]


def build_eval_turns():
    """Student submits an answer to a bank question; ground truth verdict known."""
    turns = []
    qs = {q[0]: q for q in QUESTIONS}
    auto = [q for q in QUESTIONS if q[2] in ("num", "mcq") and q[5]]
    rng.shuffle(auto)
    for i, q in enumerate(auto[:20]):
        qid, c, typ, text, ans, distr = q
        if i % 5 in (0, 3):  # ~40% correct answers
            student, correct, mc = ans, True, None
            if typ == "num" and i % 2:
                student = f"I think it's {ans}."
        else:
            mc, wrong = sorted(distr.items())[i % len(distr)]
            student, correct = wrong, False
            if typ == "num":
                student = f"My answer is {wrong}."
        turns.append({"intent": "evaluate", "concept": c, "qid": qid, "student_answer": student,
                      "gt_correct": correct, "gt_misconception": mc,
                      "text": f"Question: {text}\nMy answer: {student}\nIs this right?"})
    shorts = [
      ("q_per4", "Because without them the whole network is just one linear function, so it can't learn things like XOR.", True),
      ("q_per4", "Activation functions make the network train faster by normalising the outputs.", False),
      ("q_bp4", "The chain rule lets us multiply local derivatives backwards through the layers to get the gradient for every weight.", True),
      ("q_cv5", "Each position in the image gets its own filter, which lets the CNN learn location-specific features.", False),
      ("q_pl4", "Pooling learns which features are important by training its weights.", False),
      ("q_rn4", "We unroll the RNN over the time steps and backpropagate the gradients through all steps, summing them for the shared weights.", True),
      ("q_ls4", "Because the cell state is updated additively, gradients can flow through many steps without shrinking much.", True),
      ("q_at4", "Q, K and V are three random matrices that are fixed and never learned.", False),
    ]
    for qid, ans, ok in shorts:
        q = qs[qid]
        turns.append({"intent": "evaluate", "concept": q[1], "qid": qid, "student_answer": ans,
                      "gt_correct": ok, "gt_misconception": None,
                      "text": f"Question: {q[3]}\nMy answer: {ans}\nIs this right?"})
    return turns


def topo():
    return [c["id"] for c in CONCEPTS]


def sample_student(srng):
    """Hidden mastery respecting prerequisites: a child is rarely better known than its prereq."""
    m = {}
    for c in CONCEPTS:
        base = srng.choice([0.2, 0.85, 0.9, 0.95]) if not c["prereqs"] else srng.uniform(0.05, 0.95)
        for p in c["prereqs"]:
            base = min(base, m[p] + 0.1)
        m[c["id"]] = round(base, 2)
    # misconceptions are held on weak concepts
    mcs = []
    for c in CONCEPTS:
        if m[c["id"]] < 0.5:
            mcs += [k for k in c["misconceptions"] if srng.random() < 0.7]
    return {"mastery": m, "misconceptions": mcs}


def answer_item(student, q, srng):
    qid, c, typ, text, ans, distr = q
    if srng.random() < student["mastery"][c]:
        return ans if srng.random() > 0.05 else "?", (srng.random() > 0.05)
    held = [mc for mc in distr if mc in student["misconceptions"]]
    if held:
        return distr[held[0]], False
    if typ == "mcq" and srng.random() < 0.5:
        return ans, True
    return "I am not sure", False


def frontier(mastery, thr=0.6):
    """Ground-truth 'what next' set: weak concepts whose prerequisites are mastered."""
    pre = {c["id"]: c["prereqs"] for c in CONCEPTS}
    return [c for c in topo() if mastery[c] < thr and all(mastery[p] >= thr for p in pre[c])]


def build_next_turns(n=12):
    turns, srng = [], random.Random(11)
    auto = [q for q in QUESTIONS if q[2] in ("num", "mcq")]
    while len(turns) < n:
        st = sample_student(srng)
        fr = frontier(st["mastery"])
        if not fr or sum(t["gt_frontier"][0] == fr[0] for t in turns) >= 2:
            continue
        hist = []
        for q in auto:
            a, ok = answer_item(st, q, srng)
            hist.append({"qid": q[0], "concept": q[1], "answer": a, "correct": ok})
        turns.append({"intent": "next", "concept": None, "history": hist, "gt_frontier": fr,
                      "hidden_mastery": st["mastery"],
                      "text": "Based on my results so far, what should I study next?"})
    return turns


def main():
    course = {"concepts": CONCEPTS,
              "questions": [dict(zip(["id", "concept", "type", "text", "answer", "distractors"], q)) for q in QUESTIONS]}
    turns = []
    for c, t, paras in EXPLAIN:
        turns.append({"intent": "explain", "concept": c, "text": t, "paraphrase_of": None})
        for p in paras:
            turns.append({"intent": "explain", "concept": c, "text": p, "paraphrase_of": t})
    for c, mc, t, paras in DOUBT:
        turns.append({"intent": "doubt", "concept": c, "misconception": mc, "text": t, "paraphrase_of": None})
        for p in paras:
            turns.append({"intent": "doubt", "concept": c, "misconception": mc, "text": p, "paraphrase_of": t})
    for c, t in QUIZ:
        turns.append({"intent": "quiz", "concept": c, "text": t})
    turns += build_eval_turns()
    turns += build_next_turns()
    # interleave originals before paraphrases is preserved within groups; shuffle across groups
    # but keep every paraphrase after its original (realistic: later students ask similar things)
    originals = [t for t in turns if not t.get("paraphrase_of")]
    paras = [t for t in turns if t.get("paraphrase_of")]
    rng.shuffle(originals); rng.shuffle(paras)
    turns = originals + paras
    for i, t in enumerate(turns):
        t["id"] = f"t{i:03d}"
    (HERE / "course.json").write_text(json.dumps(course, indent=1))
    (HERE / "workload.json").write_text(json.dumps(turns, indent=1))
    from collections import Counter
    print(len(turns), Counter(t["intent"] for t in turns), "paraphrases:", len(paras))


if __name__ == "__main__":
    main()

Quick summary of what HRM is and what it buys you

HRM is a two-timescale recurrent architecture: an H (slow, abstract planner) and an L (fast, local compute) module, run in nested cycles to produce a deep latent computation in a single forward pass. 

Trains with a one-step gradient approximation / deep supervision to avoid BPTT memory costs, and uses an ACT (Q-learning) halting head to allocate compute.

Strong empirical claims: near-perfect on hard Sudoku and mazes, and big gains on ARC vs CoT models — but the ARC evaluation in the paper relied on heavy augmentation + test-time voting.

Key strengths to keep

Multi-timescale recurrence + hierarchical convergence yields real effective depth (not just stacking layers). 

Memory-efficient training idea (one-step gradient / DEQ intuition) that enables longer latent computation without full BPTT. 

ACT & inference-time scaling lets you trade compute for improved solutions on deep search tasks (useful knob). 

Where HRM is fragile — concrete limitations & corner cases (each with the paper citation)

Heavy reliance on augmentation + voting at inference

HRM’s ARC results use generating 1,000 augmented variants per test input and taking the top-2 predictions. That’s a recipe crutch — not model generalization. If you remove voting, scores collapse. 

Flat tokenized input → no object abstraction

The paper flattens grids to tokens and feeds them to sequence modules. That loses object/entity structure important for ARC tasks (shape-level ops, object relations). This increases reliance on augmentation and brittle pattern fits. 

One-step gradient is biased and may fail on some inductive algorithms

The 1-step DEQ approximation is cheap, but it discards Jacobian terms (Neumann series ≈ I) — this can bias gradient signals and hurt learning of deep algorithmic behaviors that require precise credit assignment. 

ACT halting via Q-learning is brittle

Q-learning without replay/targets is unstable in practice. HRM claims stability via architecture choices, but this can break under different tasks/added modules or in meta-training. 

No explicit external episodic memory / replay across tasks

HRM notes hierarchical memory as future work; it currently lacks a persistent mem layer that can store reusable schemas/solutions across tasks. That hurts cross-task transfer. 

No typed algorithmic primitives (constraint solvers, BFS, symmetry detectors)

HRM relies on generic H/L Transformer blocks. For many ARC puzzles, small symbolic solvers or typed modules are exponentially more sample-efficient and robust than purely learned nets.

Potential overfitting on puzzle distributions & failing OOD (transformations withheld)

Dataset construction and augmentation strategy risks training to distributional quirks; adversarial ARC-AGI-2 splits will punish this.

Lack of verifiers / formal checks for outputs

HRM learns to “hill-climb” the board but provides no independent symbolic verifier (e.g., Sudoku constraints, path optimality) to prune incorrect candidates or provide a training signal for backtracking correctness. 

Goal: surgical extensions to HRM (doable on top of the open repo)

Goal: ≥30% on ARC-AGI-2 as the high-probability target; design chosen to scale beyond that. Below: prioritized changes, how to integrate into HRM, and estimated conservative score lifts (absolute points on ARC-AGI-2) if executed properly.

1) Replace flat input embedding with object-centric encoder (Slot Attention → GNN) — High priority

What to change

Replace or augment fI(x) so that instead of only token embeddings, you compute a set of K object slots from the 2D grid (slots capture connected components, shapes, colors, positions, count, etc.), then build a k-node graph (edges = spatial/semantic relations).
How to integrate with HRM

fI(grid) → slots = SlotEncoder(grid) → graph = BuildGraph(slots) → feed slots (and optionally pooled graph features) into L and H modules (extend input signature to accept slots+graph).
Why this helps

Object abstraction gives invariance under augmentations (rot/flip/color) inside the model — reduces need for 1,000x augmentation/voting. Enables relational message passing for algorithmic ops.
Estimated uplift: +6–12% absolute (single-pass), plus huge robustness gains vs augmentation.
Reference: HRM uses tokenized grids today. 

2) Add a small persistent episodic KV / tape memory (mem0 style) — High priority

What to change

Add an external differentiable KV store with retrieval by similarity (and optional indexing by puzzle token). Provide hooks: mem.read(query), mem.write(key, value, meta). Store discovered schemas, partial solutions, and useful transformation rules.
Integration

H-module queries memory at the start of each segment; L-module can write short subsolution traces. During training, encourage retrieval via contrastive loss.
Why

ARC tasks often reuse subroutines. Persistent memory enables transfer across tasks. 

Estimated uplift: +4–8%.

3) Typed algorithmic cores (neural or symbolic) + Meta-orchestrator to choose them — Very high priority

What to add

Implement a small set of pluggable modules (callable primitives):

ConstraintPropagator(core_input) (for Sudoku-style constraints),

GridBFS(core_input) or differentiable wavefront (for mazes),

SymmetryDetector(core_input) (mirroring/rotation detectors),

SetOpCore (union/diff/count),

MorphologyCore (connected components / shape ops).

Each core exposes a soft interface so H-module can call it (e.g., attention over cores, gating weights). Cores can be implemented initially as fast symbolic procedures (C++/NumPy) and optionally distilled later into differentiable approximations.
Integration

H-module decides which core to invoke in a given cycle (via a small selector network). The core returns structured outputs that are written into the KV tape or fed back into L/H.
Why

Many ARC rules reduce to calling a small primitive. This yields algorithmic sample efficiency and better OOD transfer.
Estimated uplift: +6–12% (largest single gain).

4) Verifier + proof trace & backtracking API — High priority

What to add

A domain-specific verifier that checks candidate outputs against hard invariants (e.g., Sudoku constraints, connectivity & optimality for paths), and returns failure reasons. Integrate verifier feedback as a signal for backtracking and for training a local critic.
Integration

After a candidate ŷ is produced, run verify(ŷ). If false, return structured feedback into H-module to guide the next cycle. This formalizes HRM’s implicit backtracking into symbolic pruning.
Why

Pruning the search tree early saves compute and improves correctness. Also enables auditable final claims. 

Estimated uplift: +3–6%.

5) Fix/replace fragile 1-step gradient & stabilize ACT — Medium priority (but critical verification step)

Problems

The 1-step DEQ approx trades bias for memory savings; this can fail on tasks needing precise gradients for deep nested algorithm induction. Q-learning halting can be unstable.
Actions

Run ablations comparing (A) 1-step gradient, (B) truncated Neumann series (2–5 terms), (C) implicit diff using fixed-point solver + Jacobian-vector products, and (D) short unrolled BPTT with checkpointing on small batch size. Choose the best tradeoff.

Replace Q-learning halting with PonderNet style or supervised halting (train halting head to predict oracle halting counts from an offline run) or actor-critic with replay buffers and target nets — whichever proves most stable.
Why

This reduces training bias and stabilizes meta-controller learning.
Estimated uplift (by stabilizing & unlocking deeper learning): +3–6% (indirect but important).

6) Invariance & contrastive latent training (remove inference voting) — Low → medium priority but necessary

What to change

During training, create aggressive augmentations and enforce latent invariance using a contrastive loss or latent MSE in addition to output cross-entropy (not only test-time voting). Use equivariant layers (group convs) where appropriate.
Why

Achieve rotation/flip/color invariance inside model; no reliance on 1,000× test-time augmentation. 

Estimated uplift: +2–5% and removes the voting crutch.

7) Synthetic curriculum + meta-learning (MAML/Reptile) + self-play generator — Medium priority

What to add

Build procedure to generate synthetic ARC-style tasks that exercise primitives we care about. Use meta-training (Reptile/MAML) to learn priors for fast adaptation to new tasks. Also have a generator (learned or procedural) that creates hard puzzles for self-training.
Why

Accelerates generalization and reduces overfitting to the paper’s training set.
Estimated uplift: +2–6%.

Combined conservative projection

If you implement (1) slots+GNN, (2) KV memory, (3) typed cores + meta-orchestrator, (4) verifier, (5) stabilize gradients / ACT, and (6) invariance latent losses, a realistic, conservative combined uplift is ~25–40 absolute points on ARC-AGI-2 (starting from current HRM single-pass baseline). That makes ≥30% an achievable, high-probability target if the HRM baseline is near the 10–20% single-pass range and you apply these surgically. (Giotto’s 23% shows custom non-LLM systems can already pull ahead; we should beat them.) The paper’s augmentation/voting masks real generalization gaps — removing that crutch is the key to a credible ARC win.

Concrete integration plan (repo patch list you can hand to engineers)

All changes should be implemented as a modular extension so you can toggle features for ablations.

Fork HRM repo (paper gives link). 

Add perception/slot_encoder.py:

SlotEncoder(grid) -> slots[K, D], slot_masks (uses small CNN + positional tokens + Slot Attention). Unit test: reconstruct shapes from grid.

Add perception/graph_builder.py:

BuildGraph(slots, threshold=...) -> adjacency, edge_features.

Modify hrm.input_network (fI) signature to accept slots, adjacency and pass slot representations to L_net (extend fL to accept slots as an extra input). Keep classic token pipeline for ablation.

Add memory/kv_tape.py:

KVMemory with read(key_query), write(key, value, meta), LRU pruning, retrieval contrastive loss. Persist across mini-batches (but flushable during ablation).

Add cores/ directory:

constraint_propagator.py (fast solver + soft differentiable wrapper), bfs_core.py, symmetry_detector.py, setop_core.py. Each exposes call(core_input, params) and returns structured tensors. Initially implement symbolic, then distill.

Add meta_orchestrator.py:

Policy network: select_core = softmax(W · zH); when selected, call core and inject outputs to zL or KV. Also returns a cost estimate for CEM/MCTS budgeting.

Add verifier/verifier.py:

Task-type registry (e.g., Sudoku): verify(output, task_type) -> (ok:bool, feedback_struct). Hooks to H to drive next cycle.

Training infra:

Add train/invariance_loss.py (contrastive between augmentations in latent slot space).

Add train/meta_reptile.py support for Reptile/MAML outer loop.

Add train/grad_options.py to switch between one_step, neumann_k, implicit_diff, and bptt_trunc (small test harness to compare).

Logging & trace visualizer:

tools/trace_viewer.py to log zH/zL snapshots, selected core sequence, KV writes, verifier results, and ability to step through the reasoning trace. This is critical for debugging and as a deliverable to ARC judges.

Minimum ablation & CI test matrix (must include single-pass no-vote eval)

Essential experiments to run (each experiment compares against the HRM forked baseline with all other variables held constant):

A. Baseline = HRM open-source with no augmentation voting (single forward). Record ARC-AGI-2 score. 

B. + Slot encoder only.
C. + Slot encoder + GNN dynamics.
D. C + KV memory.
E. D + single typed core (constraint propagator).
F. E + verifier.
G. E + meta-orchestrator enabling core selection.
H. Full stack + invariance / contrastive loss (train without test-time voting).
I. Variants for gradient method: compare one_step vs neumann_k=3 vs implicit diff.
J. Halting: Q-learning vs PonderNet vs supervised halting.

For each: measure single-pass ARC-AGI-2 score, votes-free robustness to withheld augmentations, compute/time per example, and trace quality (fraction of traces passing verifier on first try).

Risks & mitigations

Risk: Cores overfit / leak task specifics. Mitigate: enforce modular interfaces and meta-training on synthetic tasks.

Risk: One-step grad bias limits learning. Mitigate: run gradient ablations early; be ready to switch to Neumann/implicit diff. 

Risk: ACT instability when adding stochastic cores. Mitigate: replace Q-learning with PonderNet / supervised halting or use replay & target nets. 

Next immediate tactical steps (what I recommend you do now)

Fork HRM repo and run the original training & single-pass eval locally to confirm baseline numbers (skip 1000× test-time voting to get a clean single-pass baseline). 

Add slot encoder + GNN and run the C ablation. This is the highest ROI and quickest win.

Parallel: implement a tiny symbolic constraint_propagator for Sudoku and a verifier for Sudoku/maze to validate the integration pattern.

Run the gradient method ablation (one-step vs neumann_k=3) on a smaller dataset to validate stability before scaling.
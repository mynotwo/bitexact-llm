# Appendix A. BitExact: reproducibility conditions and the arithmetic ceiling

Scope: exact mode of `bitexact-llm` (the original bf16 weights, integer activations) as of worktree
`bitexact-p19-fairbase`, commit `4d0b080`. Paths below are relative to `src/bitexact/`.

What was run for this appendix:

| script | what it checks | result |
|---|---|---|
| `scripts/bitexact_arith.py` | the arithmetic lemmas, in Python big integers (labels `L1`, `T1`–`T3`, `C1`–`C3`) | ALL PASS |
| `scripts/bitexact_repo.py` | the **shipped** CPU code paths, imported read-only, against big-integer / Fraction references (labels `R1`–`R6`) | ALL PASS |
| `scripts/bitexact_ceiling.py` | section A.6 from the recorded measurements | ALL PASS |

Not run: any Triton kernel (no GPU here). The plugin kernels were read against the eager rules (section A.5). GPU
identity itself rests on the repository's recorded runs (README "Bit identity";
`experiments/perf/p14_verify/RESULTS.md`), which this appendix does not renew. Two blind reviews of this appendix
against the sources (A.1–A.5 and A.6–A.7), each run twice, found the corrections that are incorporated here.

## A.1 Definitions

A *forward* maps (token ids, positions, the request's own cached keys and values, the constants file) to int64
logits; *sampling* maps (logits, temperature $t_n/t_d$, seed, generated-token index) to a token. The implementation is

- **batch-invariant** if a request's logits and tokens do not depend on which other requests share its batch, on
  padding, on its position in the batch, or on how prefill is chunked;
- **device-invariant** if they do not depend on the GPU / CPU, the kernel variant, tile sizes or split counts;
- **run-invariant** if they do not depend on thread or program scheduling.

## A.2 The three arithmetic facts everything rests on

**Theorem A1 (integer reductions).** Let $t_1,\dots,t_n$ be integers.
(a) In $\mathbb Z/2^w$ (two's-complement wrap-around) the sum is the same for every order and every grouping.
(b) If $\sum_i |t_i| \le 2^{w-1}-1$, every partial sum of every sub-multiset fits a signed $w$-bit register, so
wrap-around, saturating and trapping adders all return the true integer $\sum_i t_i$, in any order.
(c) Without the bound in (b), a saturating adder is order dependent. The maximum of integers is exact in any order.

*Proof.* (a) $\mathbb Z/2^w$ is a commutative ring. (b) $|\sum_{i\in J}t_i|\le\sum_i|t_i|$ for every $J$. (c) 8-bit
example $100+100-100$: 100 in one order, 27 in another under saturation (`T1c`). $\square$

The bound is therefore not what makes the result order independent on a wrapping machine; it is what makes the
result *correct*, independent of whether the machine's accumulator wraps or saturates, and equal across
implementations with different accumulator widths (int32 on tensor cores, int64 in the join, float64 on the CPU).

**Theorem A2 (float64 as an integer adder).** If all $t_i$ are integers and $\sum_i|t_i|\le 2^{53}$, then IEEE-754
double addition of the $t_i$ in any order and any tree, with or without fused multiply-add, in any rounding mode,
returns $\sum_i t_i$ exactly.

*Proof.* Every intermediate value is an integer of magnitude at most $2^{53}$, hence representable; an operation
whose exact result is representable returns it in every rounding mode. $\square$ (`T2`: 1,600 random trees.)

**Lemma A3 (float-assisted integer rules).** The following return the exact integer for every admissible input,
whatever the rounding mode of the float operations inside them:

| rule | float step | why the correction suffices | check |
|---|---|---|---|
| `intops.bitlen` (bit length of $0\le x<2^{62}$) | exponent of `double(x)` | conversion keeps $2^{L-1}\le\mathrm{fl}(x)\le2^{L}$; the only wrong exponent is $L+1$, undone by the test $2^{b-1}>x$ | `T3a`, `R6` |
| `intops.isqrt`, `tri_fuse._isqrt` ($x<2^{62}$) | `floor(sqrt(double(x)))` | the estimate is within 1 of $\lfloor\sqrt x\rfloor$ (relative error below $2^{-50}$ on a value below $2^{31}$); two $\pm1$ rounds repair any estimate within 2 | `T3b`, `R6` |
| `exact_fuse._unsigned_qr` ($x<2^{63}$, $d\ge1$) | none: $\hat q=\lfloor x\,\lfloor(2^{64}-1)/d\rfloor/2^{64}\rfloor$ | $0\le\lfloor x/d\rfloor-\hat q\le1$ because $2^{64}-d\lfloor(2^{64}-1)/d\rfloor\le d$ and $x<2^{64}$; one fix-up | `T3c` |
| int8 mode `tri_fuse._quant2` | `floor(float32(n)/float32(d))`, quotient $\le2^{15}$ | three float32 roundings give relative error below $2^{-22}$, absolute below 1; one down and one up correction | `T3d` |

## A.3 The linear layer

Notation: activation row $q\in\mathbb Z^K$ with $|q_k|\le2^{22}$; weight row $w\in\text{bf16}^K$.

**Lemma A4 (weights are represented exactly).** `exact/consts.py:67 decompose` returns, per row, integers $W_k$
with $|W_k|\le L_3 = 8{,}355{,}711$, a grid exponent $g$, and a sparse residual $(R_k, d)$, $0\le d\le30$,
$|R_k|<2^{30}$, with
$$w_k = W_k\,2^{g} + R_k\,2^{g-d}\quad\text{exactly, for every } k .$$
*Proof.* The function asserts it in float64 (`consts.py:104`), where both sides are exact, and asserts $d\le30$
(`consts.py:92`). Independent check `R1`: 75,520 entries including every finite bf16 bit pattern, compared as
rationals with a separately written decoder. $\square$

The one input that is *not* the bf16 value is the embedding table: `consts.py:131-135` rounds each entry half-up to
$2^{-24}$, error at most $2^{-25}$ (README: 50,498 of 262,668,288 entries change).

**Lemma A5 (digits).** `intops.split_limbs(x, n)` returns $n$ digits in $[-128,127]$ with zero remainder iff
$-128\,\tfrac{256^n-1}{255}\le x\le127\,\tfrac{256^n-1}{255}$, i.e. $x\le127$, $32{,}639$, $8{,}355{,}711$ for
$n=1,2,3$ (`L1`). In particular $|q|\le2^{22}$ and $|W|\le L_3$ always have three digits.

**Theorem A6 (the limb GEMM is exact and order-free).** With digits $q_k=\sum_i a_{k,i}256^i$,
$W_k=\sum_j b_{k,j}256^j$ and accumulators $c_s=\sum_k\sum_{i+j=s}a_{k,i}b_{k,j}$ ($s=0..4$),
$$T=\sum_k q_kW_k=\sum_{s=0}^{4}c_s\,2^{8s},\qquad |c_s|\le40{,}832\,K\le3K\cdot2^{14},\qquad |T|\le K\cdot2^{22}L_3 .$$
If $K\le52{,}593$, every $c_s$ is exact in int32 for any tile shape, any split of $K$ and any visiting order, and
$T$ is exact in int64 for $K\le2^{17}$.

*Proof.* Bilinearity. $|q|\le2^{22}$ keeps the top activation digit in $[-64,64]$ and $|W|\le L_3$ the top weight
digit in $[-127,127]$, so per element $|c_2|\le128\cdot127+128\cdot128+64\cdot128 = 40{,}832$ and the other
accumulators are smaller; $40{,}832\cdot52{,}593<2^{31}$; then Theorem A1(b). `T1a` (1,200 random orders and
splits), `T1b` (a legal pair of operands reaches 40,704). $\square$

The code's comments state the looser bound $|acc|\le3K\cdot2^{14}<2^{31}$, which gives $K\le43{,}690$; it is not
attained by legal operands. The termwise 40,832 is not attained either: 40,704 is the largest value found by a
search over the extreme points of the two digit sets and by the reviewer's enumeration, so an overflow needs
$K\ge52{,}759$ (`T1d`).

| path | file | accumulator | sufficient condition | enforced? |
|---|---|---|---|---|
| fused Triton | `exact/wmm.py:32-70` (split-K), `vllm_plugin/exact_gemm.py:59-119` (all of $K$ per program) | 5 × int32 | $K\le52{,}593$ | **no assert on $K$** in any linear path; the docstrings state $|acc|\le3K2^{14}<2^{31}$ without a $K$ |
| stacked limbs, `torch._int_mm` or `int8/gemm_sm90.py` wgmma | `exact_gemm.py:123-225` | one int32 per digit pair | $K\le131{,}071$ | no assert |
| cuBLAS | `exact/wmm.py:99-114` | same | $K\le131{,}071$ | no assert |
| CPU | `exact/wmm.py:117-121` | float64, one digit of $q$ against whole $W$ | $128\,K\,L_3\le2^{53}$, i.e. $K\le8.4\times10^{6}$ (Theorem A2) | no assert |
| attention $q\cdot k$, $p\cdot v$ | `bmm.py:84` (CUDA path: contracted dimension $<43{,}690$), `vllm_plugin/tri_exact_attn.py:146` (block-table capacity $<43{,}690$ keys) | int32 | as asserted | `assert`; none on the CPU paths, which are float64 (Theorem A2) |

All shipped shapes satisfy the conditions ($K\le14{,}336$). **Corrections:** (i) the linear paths rely on the
model's geometry and do not check $K$; with a width above 52,758 the fused kernel could overflow int32 silently
for adversarial data. (ii) `int8/gemm_sm90.py`'s docstring bound "K * 127 * 128 < 2^31" should read
$K\cdot128\cdot128$ (both digits can be −128); the conclusion is unchanged.

**Theorem A7 (one rounding).** `exact/wmm.py:132 epilogue` returns
$$y=\Bigl\lfloor\bigl(T\,2^{d}+B\bigr)2^{p}+\tfrac12\Bigr\rfloor,\quad B=\sum_kq_kR_k,\quad p=sh+g-d+24,$$
which equals $\lfloor (q\cdot w)\,2^{sh+24}+\tfrac12\rfloor$, provided (i) $B$ and the low word plus $B$ fit int64,
(ii) $p\le30$, (iii) $|y|<2^{62}$. The checked variant raises the error flag when (ii) or (iii) fails.

*Proof.* Lemma A4 gives $q\cdot w=(T2^{d}+B)2^{g-d}$. `ops.combine` forms the two-word value
$H2^{32}+L=T2^{d}+B$ and `ops.shift_round_hl` rounds it half-up in the three regimes $p\ge0$, $1\le-p<32$,
$-p\ge32$; both are compared with Fraction arithmetic in `R3` (2,288 cases). End to end, the shipped CPU linear
equals the rounded exact rational product on 840 outputs, and is identical for a row alone, for permuted rows and
for permuted $K$ (`R2`). $\square$

Condition (i) has no flag: $|B|\le r\cdot2^{22}\cdot2^{30}$ for a row with $r$ residual entries, safe for $r<2048$.
The source records only the overall residual density (about $5\times10^{-5}$ of entries, under one per row on
average); the largest per-row count is computed at load time (`exact_gemm.py:269`) and not checked against this
limit. The checked variant runs for `wo`, `wd` and the LM head; `wqkv` and `wgu` use the unchecked one and are
covered only indirectly (a $|y|<2^{31}$ flag on the `wqkv` output, raised in the stage after RoPE; the
$|g|\le2^{32}$ flag in SiLU). The Triton epilogue `exact_gemm.py:39-55 _round_shift` is the same sequence of int64
operations.

## A.4 Batch, device and run invariance

**Theorem A8 (request-causal stages).** Call a stage *request-causal* if its output for the token at position $t$
of request $r$ is a function of the stage inputs of tokens of the same request at positions $\le t$, and of
constants. A composition of request-causal stages is batch-invariant, including against prefill chunking. Every
stage of the exact forward is request-causal; all but attention are *row-local* (the output row depends on the same
input row only):

| stage | file | reduction inside | why |
|---|---|---|---|
| embedding lookup | `exact/model.py:130` | none | gather |
| RMSNorm (`rms`, `ndiv`) | `exact/ops.py:92`, `segs.py:44-51` | $\sum x^2$ over the row, int64, $\le D\,2^{50}\le2^{62}$ for $D\le4096$ | Theorem A1(b); integer square root and long division are elementwise (`R4`) |
| quantization (`quant`) | `ops.py:82` | max over the row | per-row power-of-two scale; $|q|\le2^{22}$ (`R4`) |
| linear | A.3 | $\sum_k$ | Theorems A6, A7: output row $m$ depends on $q_m$, $sh_m$ and the weights |
| RoPE, SiLU, residual add | `segs.py`, `ops.py:119` | none | elementwise integer rules and table lookups |
| attention scores, softmax, $p\cdot v$ | `bmm.py`, `ops.py:133`, `segs.py:102-105` | $\sum$ over head dim, max and $\sum$ over keys | reads the keys and values of the same request only; keys beyond the row's own position get weight 0 *before* the sum (`torch.where(ok, …, 0)`), and adding zeros does not change an exact sum; the row maximum is an exact maximum |
| attention output division | `ops.py:37` | none | exact long division per element (`R4`) |
| LM head | A.3 | $\sum_k$ | as linear |
| sampling | `sampling.py`, `intops.py:55` | max over the vocabulary | first maximum of integers; noise is a function of (seed, token index) |

*Proof.* Induction over layers and, within a layer, over positions: the key and value of position $t$ are outputs
of row-local stages, they are stored before any attention of the same step reads them (`exact/model.py`,
`vllm_plugin/exact_run.py`), and attention at position $t$ reads positions $\le t$ of its own request. Where rows
of different requests meet inside one kernel (matrix products, attention), the per-row result is an exact integer
sum or maximum, which by Theorem A1 does not depend on which other rows, tiles or splits the kernel processes. In
the plugin the isolation of requests' cache blocks is vLLM's (requests read their own block-table rows; blocks
shared through the prefix cache hold the same integers for both readers). $\square$

Note what is *not* assumed: the order of reduction is not pinned. The kernels choose tile sizes, the number of
split-K programs (`wmm.py:89`) and the number of key splits (`tri_exact_attn.py:150`) from the batch size, and the
split results are joined by an int64 sum (linear) or by atomic adds and atomic maxima in whatever order the GPU
schedules them (attention). This is exactly why a float implementation of the same kernels would not be
batch-invariant, and why the integer one is.

**Theorem A9 (conditions for bitwise reproducibility).** Two executions of exact mode return identical int64 logits
and identical tokens for a request, across batch composition, padding, cache use, GPU model, CPU, kernel variant,
tile and split choices, and scheduling, provided:

| | condition | role | status in the code |
|---|---|---|---|
| C1 | the same constants file (same SHA-256) | all tables (RoPE, $2^{-f}$, ln) and the weight decomposition are data, not recomputed | `consts.sha256`; table *generation* uses float64 `torch.pow`, `cos`, `sin`, `log1p` once, on one machine |
| C2 | no bound is violated | Theorems A1, A6, A7 need their bounds | partly flagged at run time ($|x|<2^{40}$, K/V within 3 limbs, $|y|<2^{62}$ and lost shift bits for `wo`, `wd`, LM head); partly not (list below) |
| C3 | $K\le52{,}593$ per linear and fewer than 43,690 keys | Theorem A6 | keys asserted; $K$ not |
| C4 | int8, int32, int64 two's-complement arithmetic, arithmetic right shift, IEEE-754 int→float64 conversion, `sqrt` within 2 ulp | Lemma A3 | assumed; the README's device list is the evidence |
| C5 | the same request inputs: ids, positions, seed, temperature as the rational $t_n/t_d$ | definition | — |

and *not* provided anything about: summation order, associativity, the float rounding mode, FMA contraction, tile
shape, split-K, split-KV, cuBLAS vs Triton vs CPU, CUDA graphs, `torch.compile`.

*Proof.* By C1 and C5 the inputs are equal integers. Every operation is one of: an elementwise integer rule (fully
specified under C4); a float-assisted rule covered by Lemma A3; an integer sum or maximum whose bound holds under C2
and C3 (Theorem A1) or a float64 sum of integers below $2^{53}$ (Theorem A2). Each returns the same integers on
every platform, so by induction over the stage list the logits are equal; sampling is an integer function of the
logits and of noise derived from the seed. Batch invariance is Theorem A8. $\square$

In the user's terms:

| question | answer |
|---|---|
| associativity | holds because every reduction is over integers; nothing is reordered "safely", it is simply irrelevant |
| reduction order | free; chosen from batch size and device at run time |
| accumulator width | int32 for limb products ($K\le52{,}593$ or $131{,}071$), int64 for joins and sums ($<2^{62}$), float64 only for integers $\le2^{53}$ |
| rounding mode | every rounding is an integer rule, round half up, written out as shifts and floor divisions; the float rounding mode never reaches a result |
| kernel choices | any; all return the same integers |

**What Theorem A9 does not cover.**

1. *Bounds are runtime-checked, not proven for all inputs, and not all are checked.* A raised flag turns a violated
   bound into an error instead of a different answer. The flag is global to the engine and sticky
   (`exact_run.py`, `exact_fuse.py:17-18`), so C2 is a condition on the whole process: one request's overflow
   invalidates its batch-mates. Bounds with **no** flag:
   - $K$ per linear (A.3);
   - the residual sum $B$ (fewer than 2,048 worst-case residual entries per weight row, A.3);
   - the normalized activation: `segs.ndiv` computes $x\gamma/\mathrm{rms}$ at $2^{-40}$, which fits int64 only if
     $\gamma\,|x_i|/\mathrm{rms}<2^{23}$; since $|x_i|/\mathrm{rms}$ can reach $\sqrt D$, the worst case needs
     $\gamma<2^{23}/\sqrt D$ ($2^{17}$ at $D=4096$). The long division's shift also needs $p\le84$, where
     $p\le g_e+55$ for $\gamma=g_m2^{g_e}$;
   - the `wqkv` and `wgu` epilogues (unchecked variant, covered indirectly);
   - `sampling.sample`'s `rdiv(logits * td, tn)`, which needs $|\text{logits}|<2^{63}/(2t_d)$.
   All hold with wide margins for real Llama weights; none is enforced. The eager engine also attends
   `max(pos) + 1` keys taken over the whole batch, so whether its key-count assert fires depends on the batch too;
   the values do not.
2. *Rebuilding the constants on another platform.* The tables come from a float64 math library. The README records
   equal hashes for builds on two machines (torch 2.4 and 2.6) and states that generation on ARM was not tested.
   Identity is a property of the constants file, not of the checkpoint.
3. *The reference being reproduced.* The integers are a fixed-point approximation (22-bit activations and attention
   weights) of the real-valued model; "bit-exact" is exact agreement between runs, not with fp32.
4. *Float baselines.* For a float engine with pinned tiles (`det_float.py`, vLLM's batch-invariant mode) batch
   invariance holds per kernel build. That it does not carry across GPUs or compiler versions is supported by one
   observation recorded in the memory note of the companion project (E1c: removing an identity `tl.where` changed
   0.01 % of last bits) and is not a theorem.

## A.5 Check against the plugin kernels (the path that is benchmarked)

On its default CUDA path the vLLM plugin does not call `exact/ops.py`; it re-implements each stage as a Triton
kernel (otherwise `ExactEngine.forward` runs the eager stages). What was read, line against line with the eager
rule it replaces:

| kernel (`vllm_plugin/`) | eager rule | reductions and how splits are joined | floats | differences found |
|---|---|---|---|---|
| `exact_gemm._lin_kernel`, `_stack`, `_epilogue`, `_round_shift` | `wmm` + `ops.combine` + `shift_round_hl` | 5 or 9 int32 accumulators over all of $K$; int64 join; one program per output tile, no cross-program join | none | the residual is a padded per-row list where the eager code uses `index_add_`. The path taken (fused, `_int_mm`, wgmma) is chosen from $M$ and the device (`exact_gemm.py:284-309`); by Theorem A6 all return the same $T$ |
| `exact_fuse._norm_kernel` | `ops.rms`, `segs.ndiv`, `ops.quant` | one program per row: `tl.max`, `tl.sum(xs * xs)` in int64 | `_isqrt` only (Lemma A3) | bit length is `64 - clz` instead of `frexp`; division by `//` with a sign fix, or by reciprocal (chosen by batch size, Lemma A3). Same integers |
| `exact_fuse._qkv_kernel` | `segs.rope_y`, `q_group` | max per (token, head) | none | none; the three bound flags are the eager ones (`< 2^31`, `<= LIM3`, exponent) |
| `exact_fuse._attn_out_kernel`, `_attn_recip_kernel` | `segs.attn_div`, `ops.quant` | max per row | none | long division runs 1 round instead of 3 (`NIT = 1`): exact because the shift is $FR-FV=5\le28$ |
| `exact_fuse._silu_p`, `_silu_kernel` | `ops.silu_mul`, `quant_silu` | max per row | none | none (quotients are of non-negative numerators, where truncation is floor). `_silu_cached_kernel`, the 8B variant, was not compared |
| `tri_exact_attn._xmax_kernel`, `_xacc_kernel`, `_weights` | `bmm`, `ops.softmax_w`, `exp2neg_lut`, `bmm` | per (token, KV head, key split): int32 limb dots (one digit pair per entry), int64 `den`; splits joined by `tl.atomic_max` / `tl.atomic_add` on int64; the split count comes from the number of token rows in the step and the block-table capacity (`:149-150`) | none | masked keys: the kernel zeroes $z$ and then the weight, the eager rule sets the score to $-2^{62}$ and then zeroes the weight; the kernel omits a left-shift branch that cannot occur (shift $\ge38$). Same result |
| `sampler.IntSampler.apply` → `sampler.integer_sample`, `sampling.py`, `gpu_pcg.py`; greedy token from `tri_logits._part_kernel` / `_comb_kernel` | — | first maximum over the vocabulary (per lane, then the smallest index among maxima, then over chunks) | `bitlen` inside the ln table lookup at $T>0$ (Lemma A3) | the token is the integer rule's; vLLM then receives a row that is $-\infty$ except 0 at that token, so its own float sampler (or, in an all-greedy batch, its own argmax) cannot choose otherwise |

`exact_run.py` (orchestration) was read: every token is a row, its K/V are stored before the attention of the same
step reads them, padded rows are redirected to the cache's null block. `tri_sample.py` and `tri_logp.py` are
int8-mode kernels and not part of the exact path.

Four boundaries of the guarantee that the code makes visible:

1. **Float outputs are outside it.** When a request asks for logprobs, penalties, logit bias or structured output
   (`sampler._strict`), vLLM is handed float32 copies of the integer logits (`tri_logits.py:48`). The *token* is
   still the integer rule's. Whether and where vLLM computes the logprobs it returns from those floats was not read
   here; if it does, they come from a float32 reduction over 128,256 entries, the kind of reduction the companion
   project found to depend on the row count. Theorem A9 does not cover them.
2. **The RL log-probabilities depend on a table that is not in the constants file.** `rl.int_logp` (the int8-mode
   RL path; it reads logits at the int8 constants' 16 fractional bits) is an integer rule, but its $e^{x}$ table is
   built at run time by `torch.exp` in float64 and rounded to 44 bits (`rl.py:32-40`; cached per target device,
   computed on whichever device is torch's default at that moment, CPU according to the docstring). Its docstring's
   "equal bits on any device" needs `torch.exp` to return the
   same doubles everywhere, which IEEE-754 does not require. An entry near $x=0$ flips on a 1-ulp disagreement with
   probability $2^{-9}$ (about 11 expected flips if every one of the 163,841 entries disagreed), so the exposure
   is small, but condition C1 does not cover it. Storing the table in the constants file would.
3. **Sampling options.** `top_k`, `top_p`, `min_p` and penalties are ignored by design (`sampler.py` docstring);
   temperature is replaced by the rational with denominator $\le100$ nearest to it; a request without a seed uses
   seed 0. These define which distribution is sampled, not whether it is reproducible.
4. **Speculative decoding** takes the generated-token index from device positions instead of host lengths
   (`sampler.py:172-178`); the noise key is the same, so the result is the same.

## A.6 The arithmetic ceiling

### What is claimed

Memory note `project_bitexact_arithmetic_ceiling.md` and the session of 2026-11-06 that wrote it (the figures below
appear in neither repository report): (1) one int8 limb can never hold a bf16 weight; (2) the floor of any
per-block regrouping is 2 weight limbs, 6 products against today's 9; (3) with every optimistic assumption (2.21
weight limbs × 2 activation limbs = 4.4 products, GEMM 2× faster) exact mode at batch 128 reaches about 20,000
tok/s = 58 % (1B) and 6,800 tok/s = "65 %" (8B; 6,800 / 10,677 is 64 %) of vLLM's batch-invariant mode; parity
"needs 2.4×, and the arithmetic floor affords 2×"; hence large-batch parity is unreachable by limb reduction.

### Lemmas on the number of products

Let $P$ be the number of int8×int8 tensor-core products spent per (activation, weight) pair.

**Lemma A10 (one limb).** A finite bf16 value $\pm m2^{e}$ fits one signed int8 digit on some grid iff the odd part
of $m$ is at most 127. Exactly half of the normal values fit (those with an even 8-bit significand); none with an
odd significand $\ge129$ does. A block that shares one grid fits one limb only if all its weights do.

*Proof.* On grid $2^{g}$ the digit is $\pm m2^{e-g}$, an integer only for $g\le e+\nu_2(m)$, of magnitude at least
the odd part of $m$. Enumeration of all 65,278 finite nonzero values: 32,766 fit; 32,512 of 65,024 normals (`C1`). $\square$

**Correction to (1).** "Can never hold a bf16 weight" is false per weight (half of them fit) and true per block in
practice: a block needs every significand even, probability $2^{-B}$ for independent uniform low bits, and p17
measured a fraction of 0.000 at every block size. The reason given, "8-bit significand against 7-bit limb", is
right for odd significands only.

**Correction to the limb capacities used in p17/p18.** `p17_limbspan/analyze.py:26` uses capacities of 7, 15, 23
bits for 1, 2, 3 limbs. The 7 is right; by Lemma A5 the positive ranges of 2 and 3 limbs are 32,639 and 8,355,711,
not $2^{15}-1$ and $2^{23}-1$: a positive weight with significand 255 at the top of a 15-bit (23-bit) span does not
fit and costs one more bit of grid. The shipped `decompose` handles this (the `while` loop at `consts.py:74-80`);
the p17/p18 counts do not, so 2.21 limbs / 6.63 products is a lower estimate. Size of the effect: at most 0.788
limbs with no assumption (every block with span $\le15$ affected); 0.093 limbs (0.28 products) if significands and
signs are independent and uniform and all 32 weights of a block sit in its top binade; about 0.01 if a few do. The
actual figure was not measured. It does not change any conclusion below.

**Lemma A11 (schoolbook).** With $a$ activation digits and $w$ weight digits on shared grids, the digit-pair layout
uses $P=aw$ products. $|q|\le2^{22}$ forces $a=3$; by Lemma A10, $w\ge2$ for every block that contains a weight
with an odd significand $\ge129$ (p17: the share of one-limb blocks is 0.000 to three decimals at every block
size). So $P\ge6$ for this family on these weights, and
$P=3\bar w$ for a mean of $\bar w$ weight limbs (6.63 at the measured $\bar w = 2.21$).

**Lemma A12 (fewer products than digit pairs is possible).** With signed radix-128 digits ($[-64,63]$) the sums of
two digits still fit int8, and Karatsuba's identity gives an exact dot product of two 2-digit vectors with 3 int8
products per element (schoolbook: 4), and of two 3-digit vectors with 6 (schoolbook: 9) (`C2`, every operand
checked to stay in int8). The price is range: 2 and 3 such digits hold magnitudes below $2^{13}$ and $2^{20}$,
against $2^{15}$ and $2^{23}$ for radix 256, so neither holds the engine's operands ($2^{22}$ activations, $L_3$
weights).

**Lemma A13 (counting bound for fixed layouts).** Consider any scheme that, for each element, accumulates products
$u_i(q_k)\,v_i(W_k)$, $i=1..P$, with int8 operands $u_i$ that are fixed functions of the activation and $v_i$ of the
weight, and then combines the accumulators by any function. Then $256^{P}\ge|\mathcal Q|$, where $\mathcal Q$ is the
set of activation values. For $|q|\le2^{22}$, $P\ge3$.

*Proof.* Take a row with a single nonzero weight $w$ and a row exponent $sh$ with $|w|\,2^{sh+24}\ge1$ ($sh$ is set
by the magnitude of the activation row and is not bounded above). The output is the rounding of
$q\,w\,2^{sh+24}$ (Theorem A7); two such values for different $q$ are at least 1 apart and round to different
integers, so $q\mapsto y$ is injective. The output is a function of $(u_1(q),\dots,u_P(q))$ and of $w$, so
$q\mapsto(u_i(q))_i$ is injective into a set of $256^{P}$ elements; $2^{23}+1>256^{2}$. $\square$

The bound counts operands per element for a layout that does not look at the data. A layout that chose the number
of activation digits per row or block from the data (as the weight side does with its grids) is outside it.

**Status of (2).** "Floor … is 2 weight limbs = 6 products": **proven within the schoolbook family** for 22-bit
activations (A11). **Unproven as a general floor**: the general bound proven here is $P\ge3$ (A13), and A12 shows
that the product count can fall below the digit-pair count once operands are narrower. No layout below 6 is
exhibited for the engine's actual operand ranges.

### The ceiling

Measurements (`p14_verify/RESULTS.md`, one session on host 141; 128 prompt + 128 output tokens, batch 128):

| | exact (P = 9) | vLLM batch-invariant | stock vLLM | $r_0$ = exact / BI | exact / stock |
|---|---|---|---|---|---|
| Llama-3.2-1B | 14,183.2 tok/s | 34,560.1 | 33,387.0 | 0.410 | 0.425 |
| Llama-3.1-8B | 3,773.2 | 10,677.4 | 14,054.3 | 0.353 | 0.268 |

(The p15 tree raised the 1B figure to 14,452.6, in another session and on another GPU; $r_0$ = 0.418.)

Share $f$ of the GPU kernel time spent in limb GEMMs, LM head included, with their epilogue and limb stacking
(`p14_verify/results/profile_buckets.md`, rows `repo_1b`, `repo_8b`):

| | decode step | prefill step |
|---|---|---|
| 1B | 0.729 | 0.810 |
| 8B | 0.813 | 0.835 |

`tests/vllm/bench.py` times a second, identical `generate` with vLLM's prefix cache on, while the profiler turns it
off (`p9_merge/RESULTS.md`), so the profiled prefill is larger than what the benchmark pays; the prefill step the
benchmark actually runs was not profiled. The two columns are therefore used as a range. As shares of decode wall
time rather than kernel time the decode figures are 0.709 and 0.789. Counting the attention kernel's limb products
as GEMM as well raises the shares to 0.823 / 0.865 (1B) and 0.910 / 0.882 (8B).

Assumption M1: GEMM time is proportional to $P$ at fixed kernel efficiency; the rest of the step is unchanged.
(M1 lets the epilogue and limb stacking scale with $P$ too, which overstates the saving and so can only raise the
thresholds below.)

**Theorem A14.** Under M1 the throughput ratio to a baseline at $P$ products is
$$\frac{\Theta(P)}{\Theta_{\text{base}}}=\frac{r_0}{1-f+fP/9},$$
and parity is reached iff
$$P\le P^\*(f)=\frac{9\,\bigl(r_0-(1-f)\bigr)}{f},\qquad P^\*\ \text{increasing in } f,\quad P^\*(1)=9r_0 .$$

*Proof.* Amdahl's law with the GEMM share scaled by $P/9$. $\square$

**Corollary A15 (the ceiling).**
(a) *For any $f$:* $9r_0$ = 3.69 (1B vs BI), 3.82 (1B vs stock), 3.18 (8B vs BI), 2.42 (8B vs stock). No layout with
$P\ge4$ reaches parity with either baseline, even if the GEMM were the whole step.
(b) *At the measured shares:* against BI, $P^\*$ = 1.72 (decode) to 2.45 (prefill) for the 1B and 1.85 to 2.03 for
the 8B; with attention's limb products counted, at most 2.86 and 2.60. By Lemma A13 every fixed layout for 22-bit
activations has $P\ge3$. So parity with the batch-invariant baseline is unreachable for **any fixed product
layout**, not only limb regrouping, as long as $f<1.5(1-r_0)$ = 0.884 (1B), 0.970 (8B). Against stock vLLM the same
holds for the 8B ($P^\*\le1.76$) and for the 1B in decode ($P^\*\le2.71$); at the 1B prefill share with attention
counted, $P^\*$ = 3.01 sits at the counting bound, so there only (a) applies.
(c) *Predicted exact / BI*, at the decode share .. at the prefill share:

| layout | $P$ | 1B | 8B |
|---|---|---|---|
| today | 9 | 0.410 | 0.353 |
| per-block weight grid, measured | 6.63 | 0.51 .. 0.52 | 0.45 |
| 2 weight limbs | 6 | 0.54 .. 0.56 | 0.48 .. 0.49 |
| 2.21 × 2 limbs | 4.42 | 0.65 .. 0.70 | 0.60 .. 0.61 |
| 2 × 2 limbs (activations cut to 15 bits) | 4 | 0.69 .. 0.75 | 0.64 .. 0.66 |
| Karatsuba 2 × 2 (13-bit operands) | 3 | 0.80 .. 0.89 | 0.77 .. 0.80 |
| 1 weight limb × 2 activation limbs = int8 mode | 2 | 0.95 .. 1.11 | 0.96 .. 1.01 |

The last row is a plausibility check of M1, not a proposal: int8 mode is measured at 33,251.6 and 10,775.3 tok/s
(0.96 and 1.01 of BI), and the model at the decode share predicts 32,756 and 10,272 (−1.5 %, −4.7 %). Int8 mode is
a different pipeline in other respects too, so the agreement is supporting evidence, not a proof of M1. The
hardware says the same: the int8 tensor-core peak is twice the bf16 peak (H100 datasheet: 3,958 TOPS against 1,979
TFLOPS, both with sparsity), so at equal utilisation an exact GEMM costs $P/2$ bf16 GEMMs, and parity sits near
$P=2$.

**Status of (3).**

- "Large-batch parity is unreachable by limb reduction": **proven** under M1, in the stronger forms (a) and (b).
- "58 % (1B) and 65 % (8B) at 4.4 products": **corrected**. The same model with the recorded profile gives
  65–70 % and 60–61 % (64 % and 59 % at the wall-time shares). The session's 20,000 and 6,800 tok/s correspond to
  GEMM shares of 0.57 and 0.875 (0.55 with the p15 throughput the session used); the measured shares are 0.73–0.81
  (1B) and 0.81–0.84 (8B). The 1B figure is 7–12 points too low, the 8B figure 3–4 points too high; the conclusion
  is unaffected.
- "Parity needs 2.4×, the floor affords 2×": 2.4× is the 1B figure (2.44×; 2.39× with the p15 tree); the 8B needs
  2.83× (3.72× against stock). The 2× is a GEMM-only factor and is compared with an end-to-end requirement.
  **Corrected statement:** parity needs the GEMM itself to become 3.7–5.2× (1B) / 4.4–4.9× (8B) faster, i.e.
  $P\le1.72$–$2.45$ / $1.85$–$2.03$ (lower still at the wall-time shares: 1.5 / 1.6), and no fixed exact layout
  for 22-bit activations goes below 3.

**What M1 leaves out** (so the theorem is about limb reduction, as claimed, and not about everything): a GEMM
kernel closer to the int8 tensor-core peak, and the 16–27 % of the kernel time outside the GEMM. Neither is a
product-count lever. The LM head is counted at the same $P$ as the other linears although p17 did not measure it
for the 8B.

**The low-batch claim** ("1.19× / 1.64× batch-invariant vLLM at batch 1"): arithmetic confirmed from p14
(255.6 / 214.6 = 1.191; 81.4 / 49.7 = 1.638). As a product claim it is **unproven**: the baseline runs four of five
1B GEMM shapes and all 8B shapes on a fallback 128×128×64 tile (`experiments/perf/README.md`), and the fair-baseline
run (p19) has not been executed.

## A.7 Summary

| claim | status | key step |
|---|---|---|
| integer sums are order independent | proven | Theorem A1 |
| int32 accumulators cannot overflow, $|acc|\le3K2^{14}<2^{31}$ | proven, and tightened to $40{,}832K$ ($K\le52{,}593$); **not enforced** for linears | Theorem A6 |
| CPU float64 GEMM gives the same integers | proven | Theorem A2, $128KL_3\le2^{53}$ |
| weights are the bf16 values bit for bit | proven (embedding excepted, error $\le2^{-25}$) | Lemma A4, `R1` |
| a linear output is the exact product rounded once | proven under the stated bounds | Theorem A7, `R2`, `R3` |
| batch / device / run invariance | proven under C1–C5; five bounds are unflagged | Theorems A8, A9 |
| integer log p equal on any device (`rl.int_logp`) | unproven across hosts | run-time `torch.exp` table |
| one limb can never hold a bf16 weight | corrected | Lemma A10 |
| 2 and 3 limbs hold 15 and 23 bits | corrected (32,639 and 8,355,711) | Lemma A5 |
| floor is 6 products | proven for schoolbook layouts; unproven as a general floor (proven: 3) | Lemmas A11, A12, A13 |
| large batch cannot reach vLLM's batch-invariant mode by limb reduction | proven under M1, strengthened to any fixed layout; against stock by (a) for $P\ge4$ | Corollary A15 |
| 58 % / 65 % at 4.4 products | corrected to 65–70 % / 60–61 % | `bitexact_ceiling.py` |
| "needs 2.4×, floor affords 2×" | corrected | 2.44× / 2.83× end to end; $P\le2.45$ / $2.03$ |
| 1.19× / 1.64× at batch 1 | arithmetic proven; claim unproven (handicapped baseline) | p19 |

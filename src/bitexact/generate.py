"""Loading an engine from its constants file, generation with the integer sampler, and logits hashes."""

import hashlib
import os


def load(const, device="cuda", **kw):
    """Constants (a .safetensors/.pt path or a dict from exact.consts.build / int8.consts.build) ->
    ExactLlama or IntLlama. Keyword arguments go to the model (gemm=, compiled=, n_layers=, nl=)."""
    from bitexact.constants_io import load_constants

    if isinstance(const, (str, os.PathLike)):
        c, _ = load_constants(const)
    else:
        c = const
    if "lm.limbs" in c:
        from bitexact.exact.model import ExactLlama
        return ExactLlama(c, device, **kw)
    from bitexact.int8.model import IntLlama
    return IntLlama(c, device, **kw)


def logits_sha(row):
    """SHA-256 (hex) of one int64 logits row: equal hashes <=> bit-identical logits."""
    return hashlib.sha256(row.contiguous().cpu().numpy().tobytes()).hexdigest()


def choose(model, logits, keys, tn, td, top_k=0, top_p_num=1, top_p_den=1, allowed_mask=None):
    """Tokens for logits rows [M, V]: greedy (tn = 0) or Gumbel-max at T = tn / td with the noise of
    keys [(seed, t)] (one per row), optionally filtered by integer top_k, top_p, and `allowed_mask`."""
    from bitexact.sampling import gumbel, raw_rows, sample

    fr = getattr(model, "FR", 24)
    g = gumbel(raw_rows(keys, logits.shape[-1]).to(logits.device), model.ln, fr) if tn else None
    return sample(
        logits, tn, td, g,
        top_k=top_k, top_p_num=top_p_num, top_p_den=top_p_den,
        exp2_lut=getattr(model, "exp2", None), fr=fr, allowed_mask=allowed_mask,
    )


def iter_generate(
    model, ids, max_new, tn=0, td=1, seed=0, top_k=0, top_p_num=1, top_p_den=1,
    eos_id=None, constraint=None, decode_token=None,
):
    """Yield (token_id, logits_sha_hex) step by step through the KV cache, checking model bounds at end."""
    import torch

    if constraint is not None:
        if decode_token is None:
            raise ValueError("decode_token callback is required when using a generation constraint")
        constraint.reset()

    with torch.no_grad():
        dev = model.dev
        P = len(ids)
        cache = model.new_cache(1, P + max_new)
        h = model.forward(torch.tensor([ids], device=dev), torch.arange(P, device=dev)[None], cache)[:, -1]
        for t in range(max_new):
            lg = model.logits(h)
            mask = None
            if constraint is not None:
                from bitexact.grammar import build_constraint_mask

                vocab_size = lg.shape[-1]
                allowed_ids = constraint.allowed_token_ids(decode_token, vocab_size, eos_id)
                mask = build_constraint_mask(allowed_ids, vocab_size, dev)
            y = int(
                choose(
                    model, lg, [(seed, t)], tn, td,
                    top_k=top_k, top_p_num=top_p_num, top_p_den=top_p_den, allowed_mask=mask,
                )[0]
            )
            hsh = logits_sha(lg[0])
            yield y, hsh
            if eos_id is not None and y == eos_id:
                break
            if constraint is not None:
                constraint.advance(decode_token(y))
            if t + 1 < max_new:
                h = model.forward(torch.tensor([[y]], device=dev), torch.tensor([[P + t]], device=dev), cache)[:, -1]
        model.check()


def generate(
    model, ids, max_new, tn=0, td=1, seed=0, top_k=0, top_p_num=1, top_p_den=1,
    eos_id=None, constraint=None, decode_token=None,
):
    """One prompt (list of token ids): prefill, then max_new tokens through the KV cache. Generated token t
    uses the noise keyed (seed, t). Returns (tokens, logits hashes per generated position)."""
    toks, hashes = [], []
    for y, hsh in iter_generate(
        model, ids, max_new, tn=tn, td=td, seed=seed,
        top_k=top_k, top_p_num=top_p_num, top_p_den=top_p_den, eos_id=eos_id,
        constraint=constraint, decode_token=decode_token,
    ):
        toks.append(y)
        hashes.append(hsh)
    return toks, hashes

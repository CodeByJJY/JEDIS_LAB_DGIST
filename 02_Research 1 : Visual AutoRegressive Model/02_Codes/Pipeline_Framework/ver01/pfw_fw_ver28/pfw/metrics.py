"""Logit comparison metrics (pure torch; used by verify.py and tests/test_cpu.py)."""

REL_TOL = 3e-2          # mean|a-b| / mean|a| per scale; bf16 noise is well below this, a real bug is far above
SIGN_TOL = 0.995        # fraction of bit-logit pairs whose preferred bit (logit0 > logit1) agrees


def sign_agree(a, b):
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    if a.shape[-1] != 2:                      # logits are laid out as bit pairs
        a, b = a.reshape(-1, 2), b.reshape(-1, 2)
    return ((a[:, 0] > a[:, 1]) == (b[:, 0] > b[:, 1])).float().mean().item()


def scale_metrics(a, b):
    """a: reference logits, b: engine logits (same numel) -> (relative mean abs error, sign agreement)"""
    a = a.float().reshape(b.shape)
    return ((a - b).abs().mean() / a.abs().mean()).item(), sign_agree(a, b)


def prob_tv(a, b):
    """mean |p_a(bit=0) - p_b(bit=0)| over all bit pairs, p = softmax of the 2 logits of a bit.
    This is what actually changes SAMPLING: a pair whose two logits are nearly tied flips the sign easily
    (hurts sign agreement) but its probability barely moves (tiny effect here)."""
    a = a.float().reshape(b.shape).reshape(-1, 2)
    b = b.float().reshape(-1, 2)
    return (a.softmax(-1)[:, 0] - b.softmax(-1)[:, 0]).abs().mean().item()

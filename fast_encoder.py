"""Bit-identical eager VisionTransformer.forward for the V-JEPA 2.1 encoder.

Rebuilt from the installed source with one-line edits: the residual stream is made contiguous after the modality
add (so LayerNorms skip hidden fp32 copies), and the hierarchical LayerNorms run only when their output is returned.
install(encoder) swaps the instance class to FastVisionTransformer (no new params or buffers).
Import vjepa_encoder first: it puts app.vjepa_2_1 in sys.modules.
"""
import inspect
import textwrap
import warnings

import app.vjepa_2_1.models.vision_transformer as _vt

# exact source line -> replacement; each must occur exactly once in the installed forward
_ADD = "x += self.{}_mod_embed.repeat(x.shape[0], 1, 1)"
_HIER = "if i in self.out_layers_distillation"
_EDITS = {
    _ADD.format("img"): _ADD.format("img") + "; x = x.contiguous()",
    _ADD.format("video"): _ADD.format("video") + "; x = x.contiguous()",
    _HIER + ":": _HIER + " and (training or self.return_hierarchical):",
}


class FastVisionTransformer(_vt.VisionTransformer):
    """VisionTransformer with the edited forward (set below when the source matches)."""


def _build_forward():
    orig = _vt.VisionTransformer.forward
    lines, first = inspect.getsourcelines(orig)
    hits = dict.fromkeys(_EDITS, 0)
    out = []
    for ln in lines:
        s = ln.strip()
        if s in _EDITS:
            hits[s] += 1
            ln = ln[: len(ln) - len(ln.lstrip())] + _EDITS[s] + "\n"
        out.append(ln)
    if any(n != 1 for n in hits.values()):
        return None
    # leading newlines keep tracebacks on the original line numbers
    src = "\n" * (first - 1) + textwrap.dedent("".join(out))
    ns = {}
    exec(compile(src, inspect.getsourcefile(orig), "exec"), _vt.__dict__, ns)
    fn = ns["forward"]
    fn.__qualname__ = "FastVisionTransformer.forward"
    return fn


_FORWARD = _build_forward()
if _FORWARD is not None:
    FastVisionTransformer.forward = _FORWARD


def install(encoder):
    """Swap a plain VisionTransformer to FastVisionTransformer; returns True if swapped."""
    if _FORWARD is None:
        warnings.warn("fast_encoder: VisionTransformer.forward source changed; keeping the original forward")
        return False
    if type(encoder) is not _vt.VisionTransformer:
        return False
    encoder.__class__ = FastVisionTransformer
    return True

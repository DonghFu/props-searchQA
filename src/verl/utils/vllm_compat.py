"""Narrow compatibility fix for Qwen3's untied head in vLLM 0.8.2.

The Transformers fallback prefixes bare checkpoint names with ``model.``.
Its output head is on the outer wrapper, so ``lm_head.weight`` is otherwise
ignored. Keep the upstream decoder/TP loaders and load only this outer head
through its own weight_loader. No parameter tying or checkpoint edits.
"""

from functools import wraps
from importlib.metadata import PackageNotFoundError, version
import logging

logger = logging.getLogger(__name__)
EXTENSION = "verl.utils.vllm_compat_worker.LMHeadCompatibilityExtension"


def is_untied_qwen3(config):
    return getattr(config, "model_type", None) == "qwen3" and not getattr(config, "tie_word_embeddings", True)


def wrap_transformers_weight_loader(original, default_loader):
    """Preserve streaming weights and each parameter's TP-aware loader."""
    @wraps(original)
    def load_weights(self, weights):
        if not is_untied_qwen3(self.config):
            return original(self, weights)
        params = dict(self.named_parameters())
        # A pipeline stage without an output head must retain upstream handling.
        head = params.get("lm_head.weight")
        if head is None:
            return original(self, weights)
        extra = set()

        def decoder_weights():
            for name, weight in weights:
                if name == "lm_head.weight":
                    loader = getattr(head, "weight_loader", default_loader)
                    loader(head, weight)
                    extra.add(name)
                else:
                    yield name, weight

        loaded = original(self, decoder_weights())
        return set(loaded or ()) | extra

    load_weights._verl_untied_head_fix = True
    return load_weights


def install_vllm_082_lm_head_fix():
    """Install once in the current process; worker extension repeats in spawn."""
    try:
        installed = version("vllm").split("+")[0]
    except PackageNotFoundError:
        return False
    if installed != "0.8.2":
        return False
    from vllm.model_executor.models.transformers import TransformersModel
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    original = TransformersModel.load_weights
    if getattr(original, "_verl_untied_head_fix", False):
        return False
    TransformersModel.load_weights = wrap_transformers_weight_loader(original, default_weight_loader)
    logger.warning("Applied vLLM 0.8.2 Qwen3 untied lm_head checkpoint/sync compatibility fix")
    return True


def configure_lm_head_compat(config, engine_kwargs):
    """Initialize in parent and request the same fix in each vLLM worker."""
    kwargs = dict(engine_kwargs)
    try:
        installed = version("vllm").split("+")[0]
    except PackageNotFoundError:
        return kwargs
    if installed != "0.8.2" or not is_untied_qwen3(config):
        return kwargs
    existing = kwargs.get("worker_extension_cls")
    if existing and existing != EXTENSION:
        raise ValueError(f"vLLM 0.8.2 Qwen3 lm_head fix requires worker extension {EXTENSION}; found {existing}")
    install_vllm_082_lm_head_fix()
    kwargs["worker_extension_cls"] = EXTENSION
    return kwargs


def require_loaded_output_head(model, loaded_names):
    """Do not infer from a dummy-initialized, unsynchronized output head."""
    if is_untied_qwen3(model.config) and "lm_head.weight" in dict(model.named_parameters()):
        if loaded_names is None or "lm_head.weight" not in loaded_names:
            raise RuntimeError("Qwen3 untied lm_head.weight was not loaded during FSDP-to-vLLM synchronization; refusing inference")

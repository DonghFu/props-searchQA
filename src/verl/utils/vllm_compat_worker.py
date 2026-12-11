"""Imported by vLLM before worker initialization, including spawned TP ranks."""

from verl.utils.vllm_compat import install_vllm_082_lm_head_fix

install_vllm_082_lm_head_fix()


class LMHeadCompatibilityExtension:
    """Import hook only; adds no worker methods and changes no execution API."""

    pass

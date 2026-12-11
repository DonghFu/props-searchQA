"""StepOPSD span rules for this repository's one-response-per-agent-turn rollouts."""

import re
from functools import lru_cache


_ACTION = re.compile(r"<action>\s*(.*?)\s*</action>", re.IGNORECASE | re.DOTALL)


class TokenAlignmentError(ValueError):
    """The generated IDs cannot be mapped to a verified character span."""


@lru_cache(maxsize=1)
def _byte_decoder():
    byte_values = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    char_values = list(byte_values)
    extra = 0
    for byte in range(256):
        if byte not in byte_values:
            byte_values.append(byte)
            char_values.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(byte_values, char_values)}


def _lossy_utf8_boundary(data, character):
    """Last byte boundary at a character count, including a split UTF-8 tail."""
    low, high = 0, len(data)
    while low < high:
        middle = (low + high + 1) // 2
        if len(data[:middle].decode("utf-8", errors="replace")) <= character:
            low = middle
        else:
            high = middle - 1
    return low


def causal_text_span(response, env_name):
    """Match executable content under the same one-code-block rule as AppWorld.

    Character positions are used because BPE can merge '>' with a newline;
    separately encoding '<code>' does not locate that tag reliably in a response.
    """
    if span_mode(env_name) == "code_only":
        matches = list(re.finditer(r"<code>(.*?)</code>", response, re.DOTALL))
        if len(matches) != 1:
            return None
        match = matches[0]
    else:
        match = _ACTION.search(response)
        if match is None:
            return None
    content = match.group(1)
    if not content.strip():
        return None
    start, end = match.span(1)
    return start + len(content) - len(content.lstrip()), end - len(content) + len(
        content.rstrip()
    )


def causal_token_indices(ids, tokenizer, env_name, text_span=None):
    """Token offsets overlapping the code/action body, excluding other text.

    Re-tokenization is accepted only when its IDs exactly match the rollout.
    Byte-level BPE fallback also handles noncanonical tokenizations sampled by
    a model. Both routes verify alignment rather than approximating tag lengths.
    """
    text = tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    span = text_span if text_span is not None else causal_text_span(text, env_name)
    if span is None:
        return []
    start, end = span
    if getattr(tokenizer, "is_fast", False):
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if list(encoded["input_ids"]) == list(ids):
            return [
                i
                for i, (left, right) in enumerate(encoded["offset_mapping"])
                if right > start and left < end and right > left
            ]
    # Qwen's byte-level BPE represents UTF-8 bytes through a reversible alphabet.
    # Verify the decoded bytes against the exact full response before using it.
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        decoder = _byte_decoder()
        try:
            pieces = []
            for token_id, token in zip(ids, tokenizer.convert_ids_to_tokens(ids)):
                if token is None:
                    # Qwen's padded model vocabulary can emit IDs outside its
                    # tokenizer vocabulary. A fast decoder may omit these IDs.
                    # Give them zero width ONLY after verifying that behavior;
                    # retain their original positions and causal input IDs.
                    if tokenizer.decode([token_id], skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False) != "":
                        raise KeyError(token_id)
                    pieces.append(b"")
                else:
                    pieces.append(bytes(decoder[c] for c in token))
            data = b"".join(pieces)
            if data.decode("utf-8", errors="replace") == text:
                try:
                    data.decode("utf-8")
                    left_byte, right_byte = len(text[:start].encode()), len(
                        text[:end].encode()
                    )
                except UnicodeDecodeError:
                    # Sampled BPE can contain invalid UTF-8 bytes. Its visible
                    # replacement characters still have verified byte spans.
                    left_byte = _lossy_utf8_boundary(data, start)
                    right_byte = _lossy_utf8_boundary(data, end)
                position, chosen = 0, []
                for i, piece in enumerate(pieces):
                    following = position + len(piece)
                    if piece and following > left_byte and position < right_byte:
                        chosen.append(i)
                    position = following
                return chosen
        except (KeyError, TypeError, UnicodeError):
            pass
    # A slow tokenizer can still align exactly when each prefix is decodable.
    # Refuse ambiguous/lossy prefixes rather than optimizing the wrong tokens.
    offsets = [0]
    for stop in range(1, len(ids) + 1):
        prefix = tokenizer.decode(
            ids[:stop], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if not text.startswith(prefix):
            raise TokenAlignmentError(
                "StepOPSD cannot align response token offsets; use a verified fast tokenizer"
            )
        offsets.append(len(prefix))
    return [i for i in range(len(ids)) if offsets[i + 1] > start and offsets[i] < end]


def span_mode(env_name):
    # Search-R1 places retrieved <information> in the next prompt, never in
    # the policy-generated response. WebShop likewise places page observations
    # in the prompt; its smoke rollouts can lack complete <action> tag pairs.
    # These responses are clean causal steps even when an action is malformed.
    name = str(env_name).lower()
    if name == "appworld":
        return "code_only"
    return (
        "clean_step_no_observation" if name in {"search", "webshop"} else "action_only"
    )


def peer_step_text(response, env_name):
    """Return a successful peer's generated step, or its executable action."""
    if span_mode(env_name) == "clean_step_no_observation":
        return response.strip() or None
    span = causal_text_span(response, env_name)
    return response[slice(*span)] if span else None

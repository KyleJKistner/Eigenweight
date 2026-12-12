"""Single-factor pilot revision for the pinned Qwen subject."""

from dataclasses import replace


def chat_case(case):
    # Pinned Qwen3 chat template, add_generation_prompt=True, enable_thinking=False.
    prompt = (
        "<|im_start|>user\nReturn only the exact answer.\n"
        + case.prompt
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    return replace(case, prompt=prompt)


class ChatSubject:
    """Format only the visible input. Labels, sources, interventions and budgets are unchanged."""

    def __init__(self, subject):
        self.subject = subject

    def __getattr__(self, name):
        method = getattr(self.subject, name)
        if name in (
            "generate",
            "reload_generate",
            "margins",
            "paired",
            "discover",
            "activity",
            "generate_response",
        ):

            def rendered(cases, *args, **kwargs):
                return method([chat_case(c) for c in cases], *args, **kwargs)

            return rendered
        return method


def fingerprint(path):
    """Content identity, independent of filesystem path or user-supplied alias."""
    import hashlib
    from pathlib import Path

    if str(path) == "tiny":
        return "tiny-seed-0"
    shards = sorted(Path(path).glob("model*.safetensors"))
    if not shards:
        raise ValueError("no local safetensors found")
    hashes = []
    for file in shards:
        with file.open("rb") as f:
            hashes.append(hashlib.file_digest(f, "sha256").hexdigest())
    return hashes[0] if len(hashes) == 1 else hashlib.sha256("".join(hashes).encode()).hexdigest()

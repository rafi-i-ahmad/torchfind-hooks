"""Paths, models and tiering for the hook pipeline. Edit here, not in the commands."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PROMPTS = ROOT / "prompts"
VENDOR = ROOT / "vendor"  # downloaded library sources (git-ignored)
RUNS = ROOT / "runs"  # batch runs (git-ignored)
OUT = ROOT / "out"  # final exports

# Generators: short key -> API model id. Every key here writes its own candidate set.
MODELS = {
    "sonnet": "claude-sonnet-5-5",
    "opus": "claude-opus-5-5",
    "fable": "claude-fable-5-2",
}
# The model that combines the candidate sets. It sees them as A, B, C in a random order.
MERGER = "claude-fable-5-2"

# Ceilings, not targets. They include thinking tokens, which Fable and Opus always spend: at 32,000 Fable ran out
# on the three largest torch-core shards with 31 to 34 of 36 entries written (full run, 15 December 2026).
GEN_MAX_TOKENS = 64_000
MERGE_MAX_TOKENS = 128_000

# Libraries whose symbols get the largest hook budget.
CORE_LIBS = {"torch", "numpy", "einops", "jaxtyping", "transformer_lens"}
# [min, max] hooks per entry.
TIERS = {
    1: (8, 12),  # core library, the learner writes it in a solution
    2: (5, 8),  # core library but only in given code, or another library the learner writes
    3: (3, 5),  # everything else (given-code-only symbols, builtins, stdlib)
}
SHARD_SIZE = 40
MERGE_CAP = 12  # most hooks kept per entry after merging

HOOK_TYPES = ("intent", "other_library", "maths", "code_idiom", "curriculum_use", "contrast")
REJECT_REASONS = ("incorrect", "not_discriminating", "name_leak", "not_learner_voice")

# PyPI names for the libraries whose sources are worth fetching for docstrings (import name -> PyPI name).
SOURCE_PACKAGES = {
    "einops": "einops",
    "jaxtyping": "jaxtyping",
    "transformer_lens": "transformer_lens",
    "sae_lens": "sae-lens",
    "transformers": "transformers",
    "inspect_ai": "inspect-ai",
    "nnsight": "nnsight",
    "peft": "peft",
    "plotly": "plotly",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "sklearn": "scikit-learn",
    "gymnasium": "gymnasium",
    "torchvision": "torchvision",
    "wandb": "wandb",
    "openai": "openai",
    "rich": "rich",
    "tqdm": "tqdm",
    "datasets": "datasets",
    "huggingface_hub": "huggingface_hub",
    "tabulate": "tabulate",
    "pydantic": "pydantic",
    "circuitsvis": "circuitsvis",
    "torchinfo": "torchinfo",
}
# Parts of the torch wheel that hold Python source or stubs we read (never the binaries).
TORCH_KEEP = (
    "torch/_C/__init__.pyi", "torch/_C/_VariableFunctions.pyi", "torch/nn/functional.pyi",
)
TORCH_KEEP_DIRS = (
    "torch/nn/modules/", "torch/nn/utils/", "torch/nn/parallel/", "torch/optim/", "torch/distributions/",
    "torch/utils/data/", "torch/autograd/", "torch/linalg/", "torch/cuda/", "torch/backends/", "torch/testing/",
    "torch/func/", "torch/special/", "torch/fft/", "torch/amp/", "torch/multiprocessing/", "torch/distributed/",
)
TORCH_KEEP_TOP = True  # also keep torch/*.py and torch/nn/*.py

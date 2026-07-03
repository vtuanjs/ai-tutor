"""Model tiers: a task's "weight" class, each backed by its own fallback chain.

Rather than pinning a model chain directly to every task, each task is
assigned a tier (how much model strength it needs) and each tier owns a
chain. Bumping a task's weight, or retuning what a tier resolves to, is a
config change — never a code change.
"""

from enum import Enum


class ModelTier(str, Enum):
    LIGHT = "light"
    STANDARD = "standard"
    HEAVY = "heavy"

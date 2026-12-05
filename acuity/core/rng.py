"""Deterministic seeds and ids (CONTRACTS C4)."""

import zlib

import numpy as np


def scene_seed(root_seed: int, family: str, index: int) -> int:
    sequence = np.random.SeedSequence([root_seed, zlib.crc32(family.encode()), index])
    return int(sequence.generate_state(1)[0])


def rng_for(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def make_scene_id(family: str, root_seed: int, index: int) -> str:
    return f"{family}-{root_seed}-{index:06d}"

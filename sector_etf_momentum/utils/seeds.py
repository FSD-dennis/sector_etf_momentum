"""Seed management for reproducibility."""

import random
import numpy as np
from sector_etf_momentum.config import RANDOM_SEED, NUMPY_SEED


def set_seeds(seed: int = RANDOM_SEED):
    """Set all random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    # Note: scikit-learn models accept random_state parameters directly
    # so we don't need to set a global sklearn seed


def get_random_state(seed: int = RANDOM_SEED) -> np.random.RandomState:
    """Get a numpy RandomState object with the given seed.
    
    Args:
        seed: Random seed value
        
    Returns:
        numpy RandomState object
    """
    return np.random.RandomState(seed)

"""Path utilities for project root discovery and directory management.

This module provides Path-based utilities to automatically discover the
project root and create necessary directories without hardcoding absolute paths.
"""

from pathlib import Path
from typing import Optional


def get_project_root(marker: str = "pyproject.toml") -> Path:
    """Discover the project root by searching for a marker file.
    
    Starts from the current file's directory and walks up the tree
    until it finds the marker file (typically pyproject.toml or .git).
    
    Args:
        marker: Filename to search for (default: pyproject.toml)
        
    Returns:
        Path object pointing to the project root
        
    Raises:
        FileNotFoundError: If marker file cannot be found
    """
    current = Path(__file__).resolve()
    
    # Walk up the directory tree
    for parent in [current] + list(current.parents):
        if (parent / marker).exists():
            return parent
    
    # Fallback: if we can't find the marker, assume we're in package/utils
    # and go up two levels to project root
    fallback = Path(__file__).resolve().parent.parent.parent
    if fallback.exists():
        return fallback
    
    raise FileNotFoundError(
        f"Could not find project root. Looked for '{marker}' "
        f"starting from {current}"
    )


def ensure_dir(path: Path) -> Path:
    """Create directory if it doesn't exist.
    
    Args:
        path: Directory path to create
        
    Returns:
        The same path (for chaining)
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_data_dir(root: Optional[Path] = None) -> Path:
    """Get the data directory path.
    
    Args:
        root: Project root (auto-detected if None)
        
    Returns:
        Path to data directory
    """
    if root is None:
        root = get_project_root()
    return ensure_dir(root / "data")


def get_raw_data_dir(root: Optional[Path] = None) -> Path:
    """Get the raw data directory path.
    
    Args:
        root: Project root (auto-detected if None)
        
    Returns:
        Path to raw data directory
    """
    if root is None:
        root = get_project_root()
    return ensure_dir(root / "data" / "raw")


def get_processed_data_dir(root: Optional[Path] = None) -> Path:
    """Get the processed data directory path.
    
    Args:
        root: Project root (auto-detected if None)
        
    Returns:
        Path to processed data directory
    """
    if root is None:
        root = get_project_root()
    return ensure_dir(root / "data" / "processed")


def get_outputs_dir(root: Optional[Path] = None) -> Path:
    """Get the outputs directory path.
    
    Args:
        root: Project root (auto-detected if None)
        
    Returns:
        Path to outputs directory
    """
    if root is None:
        root = get_project_root()
    return ensure_dir(root / "outputs")


def get_models_dir(root: Optional[Path] = None) -> Path:
    """Get the models directory path.
    
    Args:
        root: Project root (auto-detected if None)
        
    Returns:
        Path to models directory
    """
    if root is None:
        root = get_project_root()
    return ensure_dir(root / "outputs" / "models")


def get_metrics_dir(root: Optional[Path] = None) -> Path:
    """Get the metrics directory path.
    
    Args:
        root: Project root (auto-detected if None)
        
    Returns:
        Path to metrics directory
    """
    if root is None:
        root = get_project_root()
    return ensure_dir(root / "outputs" / "metrics")


def get_plots_dir(root: Optional[Path] = None) -> Path:
    """Get the plots directory path.
    
    Args:
        root: Project root (auto-detected if None)
        
    Returns:
        Path to plots directory
    """
    if root is None:
        root = get_project_root()
    return ensure_dir(root / "outputs" / "plots")


def get_file_path(relative_path: str, root: Optional[Path] = None) -> Path:
    """Get absolute path from a relative path.
    
    Args:
        relative_path: Path relative to project root
        root: Project root (auto-detected if None)
        
    Returns:
        Absolute Path object
    """
    if root is None:
        root = get_project_root()
    return root / relative_path

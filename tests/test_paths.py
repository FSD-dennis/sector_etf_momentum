"""Tests for path utilities."""

import pytest
from pathlib import Path

from sector_etf_momentum.utils.paths import (
    get_project_root,
    ensure_dir,
    get_data_dir,
    get_raw_data_dir,
    get_processed_data_dir,
    get_outputs_dir,
    get_models_dir,
    get_metrics_dir,
    get_plots_dir,
)


class TestPathUtilities:
    """Test path discovery and directory creation."""
    
    def test_get_project_root(self):
        """Test project root discovery."""
        root = get_project_root()
        assert root.exists()
        assert root.is_dir()
        # Should contain pyproject.toml
        assert (root / "pyproject.toml").exists()
    
    def test_ensure_dir_creates_directory(self, tmp_path):
        """Test directory creation."""
        test_dir = tmp_path / "test_subdir"
        assert not test_dir.exists()
        
        result = ensure_dir(test_dir)
        
        assert test_dir.exists()
        assert test_dir.is_dir()
        assert result == test_dir
    
    def test_ensure_dir_idempotent(self, tmp_path):
        """Test that ensure_dir is idempotent."""
        test_dir = tmp_path / "test_subdir"
        
        result1 = ensure_dir(test_dir)
        result2 = ensure_dir(test_dir)
        
        assert result1 == result2
        assert test_dir.exists()
    
    def test_get_data_dir(self):
        """Test data directory path."""
        data_dir = get_data_dir()
        assert data_dir.exists()
        assert data_dir.is_dir()
        assert data_dir.name == "data"
    
    def test_get_raw_data_dir(self):
        """Test raw data directory path."""
        raw_dir = get_raw_data_dir()
        assert raw_dir.exists()
        assert raw_dir.is_dir()
        assert raw_dir.parts[-1] == "raw"
        assert raw_dir.parts[-2] == "data"
    
    def test_get_processed_data_dir(self):
        """Test processed data directory path."""
        proc_dir = get_processed_data_dir()
        assert proc_dir.exists()
        assert proc_dir.is_dir()
        assert proc_dir.parts[-1] == "processed"
        assert proc_dir.parts[-2] == "data"
    
    def test_get_outputs_dir(self):
        """Test outputs directory path."""
        outputs_dir = get_outputs_dir()
        assert outputs_dir.exists()
        assert outputs_dir.is_dir()
        assert outputs_dir.name == "outputs"
    
    def test_directory_creation_hierarchy(self):
        """Test that all output directories are created properly."""
        # These should all create directories if they don't exist
        models_dir = get_models_dir()
        metrics_dir = get_metrics_dir()
        plots_dir = get_plots_dir()
        
        assert models_dir.exists() and models_dir.is_dir()
        assert metrics_dir.exists() and metrics_dir.is_dir()
        assert plots_dir.exists() and plots_dir.is_dir()
    
    def test_no_hardcoded_paths(self):
        """Test that paths are relative to project root, not hardcoded."""
        root = get_project_root()
        data_dir = get_data_dir()
        
        # Data dir should be under project root
        assert root in data_dir.parents
        
        # Should not contain absolute system paths in the middle
        # (this is a soft check - just ensure it's under the project)
        assert str(data_dir).startswith(str(root))

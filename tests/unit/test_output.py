"""Tests for the output module (storage and metadata)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from archeo_cluster.core.output import SessionMetadata, SessionPaths, StorageManager
from archeo_cluster.core.output.metadata import SessionStatus


class TestSessionMetadata:
    """Tests for SessionMetadata model."""

    def test_create_metadata(self) -> None:
        """Test creating a SessionMetadata instance."""
        metadata = SessionMetadata(
            session_id="abc123",
            name="test_session",
        )

        assert metadata.session_id == "abc123"
        assert metadata.name == "test_session"
        assert metadata.status == SessionStatus.CREATED
        assert metadata.version == "0.1.0"
        assert isinstance(metadata.created_at, datetime)

    def test_update_status(self) -> None:
        """Test updating session status."""
        metadata = SessionMetadata(session_id="test", name="test")
        original_updated = metadata.updated_at

        metadata.update_status(SessionStatus.DETECTING)

        assert metadata.status == SessionStatus.DETECTING
        assert metadata.updated_at >= original_updated

    def test_to_json_and_from_json(self) -> None:
        """Test JSON serialization and deserialization."""
        original = SessionMetadata(
            session_id="test123",
            name="test session",
            status=SessionStatus.DETECTION_DONE,
            input_dir="/path/to/input",
            config={"color": "#A98876"},
        )

        json_str = original.to_json()
        loaded = SessionMetadata.from_json(json_str)

        assert loaded.session_id == original.session_id
        assert loaded.name == original.name
        assert loaded.status == SessionStatus.DETECTION_DONE
        assert loaded.input_dir == original.input_dir
        assert loaded.config == original.config

    def test_save_and_load(self, tmp_path: Path) -> None:
        """Test saving and loading metadata from file."""
        metadata = SessionMetadata(
            session_id="test456",
            name="save test",
            config={"key": "value"},
        )

        metadata_path = tmp_path / "metadata.json"
        metadata.save(metadata_path)

        assert metadata_path.exists()

        loaded = SessionMetadata.load(metadata_path)
        assert loaded.session_id == metadata.session_id
        assert loaded.name == metadata.name
        assert loaded.config == metadata.config

    def test_load_nonexistent_file(self, tmp_path: Path) -> None:
        """Test loading from nonexistent file raises error."""
        with pytest.raises(FileNotFoundError):
            SessionMetadata.load(tmp_path / "nonexistent.json")


class TestStorageManager:
    """Tests for StorageManager."""

    def test_create_session(self, tmp_path: Path) -> None:
        """Test creating a new session."""
        manager = StorageManager(base_dir=tmp_path)
        paths = manager.create_session(name="test_session")

        assert paths.session_dir.exists()
        assert paths.session_dir.is_relative_to(tmp_path)
        assert paths.metadata_path.exists()
        assert paths.detection_dir.exists()
        assert paths.clustering_dir.exists()
        assert paths.analysis_dir.exists()

    def test_create_session_with_config(self, tmp_path: Path) -> None:
        """Test creating session with configuration."""
        manager = StorageManager(base_dir=tmp_path)
        config = {"color": "#A98876", "min_area": 100}

        paths = manager.create_session(
            name="configured_session",
            config=config,
            input_dir="/input/path",
        )

        assert paths.metadata.config == config
        assert paths.metadata.input_dir == "/input/path"

    def test_session_dir_name_format(self, tmp_path: Path) -> None:
        """Test session directory name format."""
        manager = StorageManager(base_dir=tmp_path)
        paths = manager.create_session(name="My Test Session!")

        dir_name = paths.session_dir.name
        assert "_" in dir_name
        assert len(dir_name.split("_")) >= 2
        assert "My_Test_Session" in dir_name or "my_test_session" in dir_name.lower()

    def test_list_sessions(self, tmp_path: Path) -> None:
        """Test listing sessions."""
        manager = StorageManager(base_dir=tmp_path)

        manager.create_session(name="session_one")
        session2 = manager.create_session(name="session_two")

        sessions = manager.list_sessions()

        assert len(sessions) == 2
        assert sessions[0].session_dir == session2.session_dir

    def test_list_sessions_empty(self, tmp_path: Path) -> None:
        """Test listing sessions when none exist."""
        manager = StorageManager(base_dir=tmp_path)
        sessions = manager.list_sessions()
        assert sessions == []

    def test_get_session(self, tmp_path: Path) -> None:
        """Test getting an existing session."""
        manager = StorageManager(base_dir=tmp_path)
        created = manager.create_session(name="test")

        loaded = manager.get_session(created.session_dir)

        assert loaded.session_dir == created.session_dir
        assert loaded.metadata.session_id == created.metadata.session_id

    def test_get_latest_session(self, tmp_path: Path) -> None:
        """Test getting the latest session."""
        manager = StorageManager(base_dir=tmp_path)

        manager.create_session(name="first")
        import time

        time.sleep(0.01)
        latest = manager.create_session(name="second")

        found = manager.get_latest_session()
        assert found is not None
        assert found.session_dir == latest.session_dir

    def test_get_latest_session_empty(self, tmp_path: Path) -> None:
        """Test getting latest session when none exist."""
        manager = StorageManager(base_dir=tmp_path)
        assert manager.get_latest_session() is None

    def test_delete_session(self, tmp_path: Path) -> None:
        """Test deleting a session."""
        manager = StorageManager(base_dir=tmp_path)
        paths = manager.create_session(name="to_delete")

        assert paths.session_dir.exists()
        manager.delete_session(paths.session_dir)
        assert not paths.session_dir.exists()

    def test_base_dir_env_override(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test ARCHEO_DATA_DIR environment variable override."""
        custom_dir = tmp_path / "custom_storage"
        monkeypatch.setenv("ARCHEO_DATA_DIR", str(custom_dir))

        manager = StorageManager()
        assert manager.base_dir == custom_dir


class TestSessionPaths:
    """Tests for SessionPaths dataclass."""

    def test_paths_properties(self, tmp_path: Path) -> None:
        """Test all path properties are correct."""
        session_dir = tmp_path / "2025-02-17_120000_test"
        metadata = SessionMetadata(session_id="test", name="test")
        paths = SessionPaths(session_dir=session_dir, metadata=metadata)

        assert paths.metadata_path == session_dir / "metadata.json"
        assert paths.detection_dir == session_dir / "detection"
        assert paths.detection_images_dir == session_dir / "detection"
        assert paths.features_csv == session_dir / "detection" / "features.csv"
        assert paths.clustering_dir == session_dir / "clustering"
        assert paths.analysis_dir == session_dir / "analysis"
        assert paths.plots_dir == session_dir / "plots"

    def test_ensure_directories(self, tmp_path: Path) -> None:
        """Test ensuring all directories are created."""
        session_dir = tmp_path / "session"
        metadata = SessionMetadata(session_id="test", name="test")
        paths = SessionPaths(session_dir=session_dir, metadata=metadata)

        paths.ensure_directories()

        assert session_dir.exists()
        assert paths.detection_dir.exists()
        assert paths.detection_images_dir.exists()
        assert paths.clustering_dir.exists()
        assert paths.analysis_dir.exists()
        assert paths.plots_dir.exists()

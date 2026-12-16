import json
import logging
from pathlib import Path
from typing import Optional

import pytest
from git import Repo

from labcore.utils import misc


class FakeDist:
    def __init__(
        self, name: str, version: str, location: Path, direct_url: Optional[dict] = None
    ):
        self.metadata = {"Name": name}
        self.version = version
        self._location = location
        self._direct_url = direct_url

    def locate_file(self, path: str) -> Path:
        return self._location / path

    def read_text(self, filename: str) -> Optional[str]:
        if filename == "direct_url.json" and self._direct_url is not None:
            return json.dumps(self._direct_url)
        return None


def make_repo(path: Path, dirty: bool = False) -> Repo:
    path.mkdir(parents=True, exist_ok=True)
    repo = Repo.init(path)
    with repo.config_writer() as cw:
        cw.set_value("user", "name", "test")
        cw.set_value("user", "email", "test@example.com")
    (path / "file.txt").write_text("hello")
    repo.index.add(["file.txt"])
    repo.index.commit("initial")
    if dirty:
        (path / "file.txt").write_text("changed")
    return repo


def editable(path: Path) -> dict:
    return {"url": path.as_uri(), "dir_info": {"editable": True}}


@pytest.fixture
def run_with(monkeypatch):
    def _run(*dists):
        monkeypatch.setattr(misc, "distributions", lambda: list(dists))
        return misc.get_environment_packages()

    return _run


def test_non_editable_in_dirty_repo_gets_version(tmp_path, run_with, caplog):
    make_repo(tmp_path, dirty=True)
    site_packages = tmp_path / ".venv" / "lib" / "site-packages"
    site_packages.mkdir(parents=True)
    dist = FakeDist("pandas", "2.2.0", site_packages)

    with caplog.at_level(logging.WARNING):
        packages = run_with(dist)

    assert packages == {"pandas": "2.2.0"}
    assert caplog.records == []


def test_editable_in_clean_repo_gets_commit_hash(tmp_path, run_with):
    repo = make_repo(tmp_path / "src")
    dist = FakeDist("mypkg", "0.1", tmp_path / "site", editable(tmp_path / "src"))

    assert run_with(dist) == {"mypkg": repo.head.commit.hexsha}


def test_editable_in_dirty_repo_gets_uncommitted_changes(tmp_path, run_with, caplog):
    make_repo(tmp_path / "src", dirty=True)
    dist = FakeDist("mypkg", "0.1", tmp_path / "site", editable(tmp_path / "src"))

    with caplog.at_level(logging.WARNING):
        packages = run_with(dist)

    assert packages == {"mypkg": "uncommitted-changes"}
    assert any("mypkg" in r.getMessage() for r in caplog.records)


def test_editable_not_in_git_repo_gets_version(tmp_path, run_with):
    src = tmp_path / "src"
    src.mkdir()
    dist = FakeDist("mypkg", "0.1", tmp_path / "site", editable(src))

    assert run_with(dist) == {"mypkg": "0.1"}


def test_duplicate_editable_entry_not_overwritten_by_plain_version(tmp_path, run_with):
    repo = make_repo(tmp_path / "src")
    editable_dist = FakeDist(
        "mypkg", "0.1", tmp_path / "site", editable(tmp_path / "src")
    )
    plain_dist = FakeDist("mypkg", "0.1", tmp_path / "src")

    assert run_with(editable_dist, plain_dist) == {"mypkg": repo.head.commit.hexsha}

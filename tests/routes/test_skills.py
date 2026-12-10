import gzip
import hashlib
import io
import os
import shutil
import tarfile
from pathlib import Path
from typing import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gpustack.routes import skills
from gpustack.routes.routes import api_router

SKILL_NAME = "gpustack-model-management"
AGENT_SKILLS = "/.well-known/agent-skills"
LEGACY_SKILLS = "/.well-known/skills"
BUNDLED_SKILL = Path(__file__).resolve().parents[2] / "skills" / SKILL_NAME
BUNDLED_FILES = {
    "SKILL.md",
    "references/api.md",
    "references/gotchas.md",
    "references/openclaw.md",
}


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(api_router)
    with TestClient(app) as test_client:
        yield test_client


def test_archive_discovery(client: TestClient):
    index = client.get(f"{AGENT_SKILLS}/index.json")
    assert index.status_code == 200
    payload = index.json()
    assert (
        payload["$schema"]
        == "https://schemas.agentskills.io/discovery/0.2.0/schema.json"
    )
    entry = next(item for item in payload["skills"] if item["name"] == SKILL_NAME)
    assert entry["type"] == "archive"
    assert entry["description"].startswith("Inspect, deploy, scale, restart")
    assert entry["url"] == f"{AGENT_SKILLS}/{SKILL_NAME}.tar.gz"

    response = client.get(entry["url"])
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/gzip"
    assert response.headers["cache-control"] == "public, no-cache"
    assert entry["digest"] == f"sha256:{hashlib.sha256(response.content).hexdigest()}"
    assert response.content[4:8] == b"\x00" * 4
    assert gzip.decompress(response.content)[257:265] == b"ustar\x0000"

    with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive:
        members = archive.getmembers()
        assert members[0].name == "SKILL.md"
        assert BUNDLED_FILES <= set(archive.getnames())
        for member in members:
            assert member.isfile()
            assert (member.mtime, member.uid, member.gid, member.mode) == (
                0,
                0,
                0,
                0o644,
            )
            assert member.pax_headers == {}
            assert (
                archive.extractfile(member).read()
                == (BUNDLED_SKILL / member.name).read_bytes()
            )


def test_legacy_discovery_and_file_downloads(client: TestClient):
    index = client.get(f"{LEGACY_SKILLS}/index.json")
    assert index.status_code == 200
    entry = next(item for item in index.json()["skills"] if item["name"] == SKILL_NAME)
    assert entry["description"].startswith("Inspect, deploy, scale, restart")
    assert entry["files"][0] == "SKILL.md"
    assert BUNDLED_FILES <= set(entry["files"])
    for path in BUNDLED_FILES:
        response = client.get(f"{LEGACY_SKILLS}/{SKILL_NAME}/{path}")
        assert response.status_code == 200
        assert response.headers["content-type"] == "text/markdown; charset=utf-8"
        assert response.headers["cache-control"] == "public, no-cache"
        assert response.content == (BUNDLED_SKILL / path).read_bytes()


def test_wrapped_archive_download(client: TestClient):
    response = client.get(f"/skills/{SKILL_NAME}.tar.gz")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/gzip"
    assert response.headers["cache-control"] == "public, no-cache"
    assert (
        response.headers["content-disposition"]
        == f'attachment; filename="{SKILL_NAME}.tar.gz"'
    )
    with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive:
        assert {f"{SKILL_NAME}/{path}" for path in BUNDLED_FILES} <= set(
            archive.getnames()
        )
        assert (
            archive.extractfile(f"{SKILL_NAME}/SKILL.md").read()
            == (BUNDLED_SKILL / "SKILL.md").read_bytes()
        )


def test_skill_routes_are_excluded_from_openapi(client: TestClient):
    paths = client.get("/openapi.json").json()["paths"]
    assert not any(
        path.startswith((AGENT_SKILLS, LEGACY_SKILLS, "/skills/")) for path in paths
    )


@pytest.mark.parametrize(
    "path",
    [
        f"{AGENT_SKILLS}/unknown.tar.gz",
        f"{AGENT_SKILLS}/{SKILL_NAME}.zip",
        f"/skills/{SKILL_NAME}.tgz",
        "/skills/unknown.tar.gz",
        f"{LEGACY_SKILLS}/unknown/SKILL.md",
        f"{LEGACY_SKILLS}/{SKILL_NAME}/references/unknown.md",
        f"{LEGACY_SKILLS}/{SKILL_NAME}/%2e%2e/%2e%2e/pyproject.toml",
        f"{LEGACY_SKILLS}/{SKILL_NAME}/references/%2e%2e/SKILL.md",
        f"{LEGACY_SKILLS}/{SKILL_NAME}/references%5capi.md",
        f"{AGENT_SKILLS}/%2e%2e%2f{SKILL_NAME}.tar.gz",
    ],
)
def test_skill_routes_return_404_for_unlisted_paths(client: TestClient, path: str):
    assert client.get(path).status_code == 404


@pytest.mark.parametrize(
    ("directory_name", "frontmatter"),
    [
        ("sample", "Sample without frontmatter."),
        ("sample", "---\nname: sample\ndescription: Sample"),
        ("sample", "---\n[invalid\n---\n"),
        ("sample", "---\n- sample\n---\n"),
        ("sample", "---\nname: another\ndescription: Sample\n---\n"),
        ("sample", "---\nname: true\ndescription: Sample\n---\n"),
        ("invalid--name", "---\nname: invalid--name\ndescription: Sample\n---\n"),
        ("a" * 65, f"---\nname: {'a' * 65}\ndescription: Sample\n---\n"),
        ("sample", "---\nname: sample\ndescription: true\n---\n"),
        ("sample", "---\nname: sample\ndescription: ' '\n---\n"),
        ("sample", f"---\nname: sample\ndescription: {'a' * 1025}\n---\n"),
    ],
)
def test_catalog_skips_invalid_frontmatter(
    tmp_path: Path, directory_name: str, frontmatter: str
):
    package_dir = tmp_path / "gpustack"
    skill_dir = package_dir / "skills" / directory_name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(frontmatter, encoding="utf-8")

    assert skills._load_catalog(package_dir) == {}


def test_catalog_uses_installed_skills_and_excludes_hidden_files_and_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: TestClient
):
    package_dir = tmp_path / "gpustack"
    skill_dir = package_dir / "skills" / "sample"
    source_dir = tmp_path / "skills" / "source-only"
    source_dir.mkdir(parents=True)
    (source_dir / "SKILL.md").write_text(
        "---\nname: source-only\ndescription: Source Skill\n---\n", encoding="utf-8"
    )
    assert skills._load_catalog(package_dir) == {}
    (tmp_path / "pyproject.toml").touch()
    assert list(skills._load_catalog(package_dir)) == ["source-only"]

    for folder in ("references", ".private", "nested/__pycache__"):
        (skill_dir / folder).mkdir(parents=True)
        (skill_dir / folder / "detail.md").write_bytes(b"Detail")
    doc = skill_dir / "SKILL.md"
    doc.write_text(
        "---\nname: sample\ndescription: Sample Skill\n---\n", encoding="utf-8"
    )
    (skill_dir / ".hidden.md").write_bytes(b"Hidden")
    (skill_dir / "references" / "data.bin").write_bytes(b"\x00\xff")
    (skill_dir / "references" / "linked.md").symlink_to(source_dir / "SKILL.md")
    (skill_dir / "linked-folder").symlink_to(source_dir, target_is_directory=True)
    (skill_dir.parent / "source-only").symlink_to(source_dir, target_is_directory=True)
    (skill_dir.parent / "linked-doc").mkdir()
    external_doc = tmp_path / "external.md"
    external_doc.write_text(
        "---\nname: linked-doc\ndescription: External Skill\n---\n", encoding="utf-8"
    )
    (skill_dir.parent / "linked-doc" / "SKILL.md").symlink_to(external_doc)

    catalog = skills._load_catalog(package_dir)
    assert list(catalog) == ["sample"]
    assert list(catalog["sample"].files) == [
        "SKILL.md",
        "references/data.bin",
        "references/detail.md",
    ]
    os.utime(doc, (1, 1))
    assert skills._load_catalog(package_dir) == catalog

    monkeypatch.setattr(skills, "_CATALOG", catalog)
    shutil.rmtree(skill_dir)
    response = client.get(f"{LEGACY_SKILLS}/sample/references/data.bin")
    assert response.status_code == 200
    assert response.content == b"\x00\xff"
    assert response.headers["content-type"] == "application/octet-stream"
    for path in (
        ".hidden.md",
        ".private/detail.md",
        "nested/__pycache__/detail.md",
        "references/linked.md",
        "linked-folder/SKILL.md",
    ):
        assert client.get(f"{LEGACY_SKILLS}/sample/{path}").status_code == 404


def test_missing_skills_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, client: TestClient
):
    (tmp_path / "pyproject.toml").touch()
    monkeypatch.setattr(skills, "_CATALOG", skills._load_catalog(tmp_path / "gpustack"))

    for prefix in (AGENT_SKILLS, LEGACY_SKILLS):
        assert client.get(f"{prefix}/index.json").json()["skills"] == []
    assert client.get(f"{AGENT_SKILLS}/{SKILL_NAME}.tar.gz").status_code == 404
    assert client.get(f"{LEGACY_SKILLS}/{SKILL_NAME}/SKILL.md").status_code == 404
    assert client.get(f"/skills/{SKILL_NAME}.tar.gz").status_code == 404

"""Stage curated runtime files and build an offline wheel in a build-only venv."""
from __future__ import annotations

import argparse
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

PACKAGE_DIR_NAME = "nonebot_plugin_harness_acp"
MANIFEST = "scripts/wheel-runtime-files.txt"
STAGE_ROOT_FILES = (
    "pyproject.toml", "README.md", "LICENSE", "NOTICE", "NoneBotPlugin.svg",
    ".env.example", "chat_config.example.yaml", "misc_config.example.yaml",
    "media_config.example.yaml", "user_lists.example.yaml", "wake_limits.example.yaml",
    "feedback_rules.example.yaml",
)
_TOP_LEVEL_RUNTIME = {"__init__.py", "adapter_norm.py", "config.py", "utils.py", "cli.py"}
_RUNTIME_DIRS = {"core", "handlers", "mcp", "memory", "tasks", "skill"}


def _regular_file(root: Path, name: str) -> Path:
    path = root
    parts = PurePosixPath(name).parts
    for i, part in enumerate(parts):
        path = path / part
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError as exc:
            raise ValueError(f"missing release file: {name}") from exc
        if stat.S_ISLNK(mode):
            raise ValueError(f"symlink in release file: {name}")
        if not (stat.S_ISREG(mode) if i == len(parts) - 1 else stat.S_ISDIR(mode)):
            raise ValueError(f"not a regular release file: {name}")
    return path


def _runtime_files(source: Path) -> tuple[str, ...]:
    lines = _regular_file(source, MANIFEST).read_text(encoding="utf-8").splitlines()
    entries = tuple(line for line in lines if line and not line.startswith("#"))
    prefix = PACKAGE_DIR_NAME + "/"
    if any(not name.startswith(prefix) for name in entries):
        raise ValueError("runtime manifest entries must begin with " + prefix)
    names = tuple(name.removeprefix(prefix) for name in entries)
    if list(names) != sorted(set(names)) or not _TOP_LEVEL_RUNTIME.issubset(names):
        raise ValueError("runtime manifest must be sorted, unique and include runtime entry points")
    for name in names:
        p = PurePosixPath(name)
        nested_python = (
            len(p.parts) > 1 and p.parts[0] in _RUNTIME_DIRS and p.suffix == ".py"
            and all(part.isidentifier() for part in p.parts[:-1]) and p.stem.isidentifier()
            and not any(part in {"tests", "scripts", "__pycache__"} for part in p.parts[:-1])
            and not p.stem.startswith("test_")
        )
        if name != p.as_posix() or not (name in _TOP_LEVEL_RUNTIME or nested_python or name == "skill/SKILL.md"):
            raise ValueError(f"invalid runtime manifest entry: {name}")
    return entries


def stage_tree(source: Path, staging: Path) -> Path:
    """Copy exact files only; reject dirty/overlapping trees and selected symlinks."""
    if source.is_symlink() or staging.is_symlink():
        raise ValueError("source and staging must not be symlinks")
    source, staging = source.resolve(), staging.resolve()
    if staging.is_relative_to(source) or source.is_relative_to(staging):
        raise ValueError("source and staging must not overlap")
    if staging.exists() and (not staging.is_dir() or any(staging.iterdir())):
        raise ValueError("expected an empty staging directory")
    runtime = _runtime_files(source)
    files = [(name, _regular_file(source, name)) for name in STAGE_ROOT_FILES]
    files += [(name, _regular_file(source, name)) for name in runtime]
    for name, path in files:
        target = staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    return staging


def _check_payload(wheel: Path, stage: Path) -> None:
    expected = {
        p.relative_to(stage).as_posix() for p in (stage / PACKAGE_DIR_NAME).rglob("*") if p.is_file()
    }
    metadata = {"METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD"}
    with zipfile.ZipFile(wheel) as archive:
        members = archive.namelist()
        names = set(members)
        prefixes = {name.split("/", 1)[0] for name in names if name.split("/", 1)[0].endswith(".dist-info")}
        allowed_licenses = {f"{p}/{name}" for p in prefixes for name in (
            "licenses/LICENSE", "LICENSE", "licenses/NOTICE", "NOTICE")}
        required = expected | {f"{p}/{name}" for p in prefixes for name in metadata}
        licenses = names & allowed_licenses
        if (len(names) != len(members) or len(prefixes) != 1 or not required <= names
                or names - required - allowed_licenses or len(licenses) != 2):
            raise RuntimeError(f"unexpected wheel layout: missing={sorted(required - names)}, "
                               f"extra={sorted(names - required - allowed_licenses)}, license files={sorted(licenses)}")
        for name in expected:
            if archive.read(name) != (stage / name).read_bytes():
                raise RuntimeError(f"wheel payload differs from staging: {name}")
        for source_name in ("LICENSE", "NOTICE"):
            member, = (name for name in licenses if name.endswith("/" + source_name))
            if archive.read(member) != (stage / source_name).read_bytes():
                raise RuntimeError(f"wheel {source_name} differs from staging")


def build_wheel(
    source: Path, dist: Path, *, staging: Path | None = None, timeout: float = 600,
    python: str | None = None,
) -> Path:
    """Build and audit before copying the result to dist; staging stays clean."""
    dist = dist.resolve()
    if dist.is_relative_to(source.resolve()) or (staging is not None and dist.is_relative_to(staging.resolve())):
        raise ValueError("dist must be outside source and staging")
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        stage = stage_tree(source, staging if staging is not None else scratch / "stage")
        build = scratch / "build"
        output = scratch / "wheel"
        home = scratch / "home"
        home.mkdir()
        shutil.copytree(stage, build)
        env = {"HOME": str(home), "PATH": os.defpath, "PIP_CONFIG_FILE": os.devnull,
               "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
               # Wheel uses the ZIP epoch when no reproducible-build timestamp is supplied.
               "SOURCE_DATE_EPOCH": os.environ.get("SOURCE_DATE_EPOCH", "315532800")}
        result = subprocess.run(
            [python or sys.executable, "-B", "-m", "pip", "--disable-pip-version-check", "wheel", ".",
             "--no-index", "--no-deps", "--no-build-isolation", "--no-cache-dir", "--wheel-dir", str(output)],
            cwd=build, env=env, capture_output=True, text=True, timeout=timeout,
        )
        if result.returncode:
            raise RuntimeError(f"wheel build failed ({result.returncode})\n{result.stdout}\n{result.stderr}")
        sys.stderr.write(result.stdout + result.stderr)
        wheels = sorted(output.glob("*.whl"))
        if len(wheels) != 1:
            raise RuntimeError(f"expected one wheel; got {wheels}")
        _check_payload(wheels[0], stage)
        dist.mkdir(parents=True, exist_ok=True)
        target = dist / wheels[0].name
        with target.open("xb") as stream, wheels[0].open("rb") as built:
            shutil.copyfileobj(built, stream)
        return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--staging", type=Path)
    args = parser.parse_args(argv)
    print(build_wheel(args.source, args.dist, staging=args.staging))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

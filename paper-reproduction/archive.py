#!/usr/bin/env python3
"""Create, verify, and restore the paper's split, lossless artifact archive.

Uses only the Python standard library. The manifest is the authority for which
repository-relative files may be restored; existing unequal files are refused.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
MANIFEST = HERE / "artifact-manifest.json"
CHUNK_BYTES = 48 * 1024 * 1024


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def safe_path(root, relative):
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe archive path: {relative}")
    root = root.resolve()
    result = root.joinpath(*path.parts).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"Path leaves destination: {relative}")
    return result


def check(path, entry):
    if not path.is_file():
        raise ValueError(f"Missing file: {path}")
    if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
        raise ValueError(f"Size/hash mismatch: {path}")


def create(selection_path):
    selection = json.loads(selection_path.read_text())
    archive_dir = HERE / "archive"
    archive_dir.mkdir(exist_ok=True)
    if list(archive_dir.glob("paper-artifacts.tar.gz.part*")):
        raise ValueError("Archive already exists; refusing to replace it")
    records = []
    for relative in selection["paths"]:
        path = safe_path(REPO, relative)
        if not path.is_file():
            raise ValueError(f"Missing selected artifact: {relative}")
        records.append({"path": relative, "bytes": path.stat().st_size,
                        "sha256": digest(path)})
    # Temporary storage is beside the archive, avoiding a small system /tmp.
    with tempfile.TemporaryDirectory(dir=HERE, prefix=".archive-tmp-") as work:
        packed = Path(work) / "paper-artifacts.tar.gz"
        # Store file contents even when selected paths are symlinks/hardlinks;
        # restore deliberately accepts only regular, independently checked files.
        with tarfile.open(packed, "w:gz", compresslevel=6, dereference=True) as archive:
            for entry in records:
                print("Archiving", entry["path"], flush=True)
                archive.add(REPO / entry["path"], arcname=entry["path"], recursive=False)
        chunks = []
        with packed.open("rb") as stream:
            index = 0
            while block := stream.read(CHUNK_BYTES):
                name = f"paper-artifacts.tar.gz.part{index:03d}"
                path = archive_dir / name
                path.write_bytes(block)
                chunks.append({"path": f"archive/{name}", "bytes": len(block),
                               "sha256": digest(path)})
                index += 1
    manifest = {"format": 1, "description": selection["description"],
                "source_commit": selection["source_commit"],
                "limitations": selection["limitations"],
                "files": records, "chunks": chunks}
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Created {len(chunks)} chunks, {sum(c['bytes'] for c in chunks):,} bytes")


def verify_or_restore(destination=None, sources=None):
    manifest = json.loads(MANIFEST.read_text())
    expected = {entry["path"]: entry for entry in manifest["files"]}
    if len(expected) != len(manifest["files"]):
        raise ValueError("Duplicate manifest paths")
    if sources is not None:
        for name, entry in expected.items():
            check(safe_path(sources, name), entry)
        print(f"Verified {len(expected)} original/restored files")
        return
    for chunk in manifest["chunks"]:
        check(safe_path(HERE, chunk["path"]), chunk)
    with tempfile.TemporaryDirectory(dir=HERE, prefix=".archive-tmp-") as work:
        packed = Path(work) / "paper-artifacts.tar.gz"
        with packed.open("wb") as out:
            for chunk in manifest["chunks"]:
                with safe_path(HERE, chunk["path"]).open("rb") as source:
                    shutil.copyfileobj(source, out)
        seen = set()
        with tarfile.open(packed, "r:gz") as archive:
            for member in archive:
                if member.name not in expected or member.name in seen or not member.isfile():
                    raise ValueError(f"Unexpected archive member: {member.name}")
                entry = expected[member.name]
                if member.size != entry["bytes"]:
                    raise ValueError(f"Invalid member size: {member.name}")
                target = safe_path(destination, member.name) if destination else None
                if target and target.exists():
                    check(target, entry)
                    target = None  # Equal existing files are left untouched.
                extracted = Path(work) / "member.tmp"
                h = hashlib.sha256()
                with archive.extractfile(member) as source, extracted.open("wb") as out:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        h.update(block)
                        out.write(block)
                if h.hexdigest() != entry["sha256"]:
                    raise ValueError(f"Corrupt member: {member.name}")
                if target:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    # Publish atomically without replacing an existing destination.
                    # A failed/interrupted copy cannot leave a partial target file.
                    pending = None
                    try:
                        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".paper-restore-", delete=False) as out:
                            pending = Path(out.name)
                            with extracted.open("rb") as source:
                                shutil.copyfileobj(source, out)
                        os.link(pending, target)
                    finally:
                        if pending is not None:
                            pending.unlink(missing_ok=True)
                extracted.unlink()
                seen.add(member.name)
        if seen != set(expected):
            raise ValueError("Archive is missing manifest entries")
    print(f"Verified {'and restored ' if destination else ''}{len(seen)} artifacts")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("create", help="Build once from a selection JSON")
    build.add_argument("selection", type=Path)
    verify = commands.add_parser("verify", help="Verify chunk and every member checksum")
    verify.add_argument("--sources", type=Path, help="Instead verify files under this repository root")
    restore = commands.add_parser("restore", help="Verify and restore; refuses unequal existing files")
    restore.add_argument("--destination", type=Path, default=REPO)
    args = parser.parse_args()
    if args.command == "create":
        create(args.selection)
    else:
        verify_or_restore(getattr(args, "destination", None), getattr(args, "sources", None))


if __name__ == "__main__":
    main()

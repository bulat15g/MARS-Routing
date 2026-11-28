"""Produce or verify the deterministic, content-addressed MARS test snapshot.

Run from repository root. tests/release is excluded from the payload to avoid
self-reference; its manifest is then explicitly added to the archive. No git
operations, network access, imports of the implementation, or model loading.
"""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_NAMES = {
    ".git", "__pycache__", ".pytest_cache", ".DS_Store", ".venv",
    "venv", "build", "dist", "results", "formal",
}


def payload():
    files = {}
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if (EXCLUDED_NAMES.intersection(relative.parts)
                or relative.is_relative_to("tests/release")
                or any(part.endswith(".egg-info") for part in relative.parts)
                or path.name.startswith(("._", ".coverage"))
                or not path.is_file()):
            continue
        files[relative.as_posix()] = path.read_bytes()
    return files


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--release-dir", required=True, type=Path, help="external release destination")
    parser.add_argument("--version", required=True)
    parser.add_argument("--revision", help="final code commit; required to create a release")
    args = parser.parse_args()
    if args.release_dir.resolve().is_relative_to(ROOT.resolve()):
        raise SystemExit("release destination must be outside the repository")
    files = payload()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    canonical = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    tree_hash = hashlib.sha256(canonical).hexdigest()
    release = args.release_dir
    manifest_path = release / "manifest.json"
    archive_path = release / f"{args.version}.tar.gz"
    if args.verify:
        manifest = json.loads(manifest_path.read_text())
        assert manifest["files"] == hashes, "payload changed or incomplete"
        assert manifest["payload_sha256"] == tree_hash
        checksum_path = release / "SHA256SUMS"
        if not checksum_path.exists():
            checksum_path = Path("SHA256SUMS")
        checksum = checksum_path.read_text().split()[0]
        archive_to_check = archive_path if archive_path.exists() else Path(archive_path.name)
        if archive_to_check.exists():
            assert hashlib.sha256(archive_to_check.read_bytes()).hexdigest() == checksum
        print(json.dumps({"version": manifest["version"], "files": len(files),
                          "payload_sha256": tree_hash, "archive_sha256": checksum}))
        return
    if not args.revision:
        raise SystemExit("--revision must identify the final committed code before packaging")
    release.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists() or archive_path.exists():
        raise SystemExit("release exists; choose a new destination/version, do not overwrite")
    manifest = {"version": args.version, "payload_sha256": tree_hash,
                "base_git_revision": args.revision,
                "git_tag_created": False,
                "scope": "source snapshot using the test-archive profile, which excludes formal/",
                "payload_hash_definition": "SHA256 of sorted compact JSON mapping relative UTF-8 paths to SHA256 bytes",
                "excluded": sorted(EXCLUDED_NAMES) + ["tests/release/**", "*.egg-info",
                                                      ".coverage*", "._*"],
                "files": hashes}
    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    manifest_path.write_bytes(manifest_bytes)
    files["tests/release/manifest.json"] = manifest_bytes
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            info.mtime = 0
            archive.addfile(info, io.BytesIO(data))
    compressed = gzip.compress(stream.getvalue(), mtime=0)
    archive_path.write_bytes(compressed)
    checksum = hashlib.sha256(compressed).hexdigest()
    (release / "SHA256SUMS").write_text(f"{checksum}  {archive_path.name}\n")
    print(json.dumps({"version": args.version, "files": len(hashes),
                      "payload_sha256": tree_hash, "archive_sha256": checksum}))


if __name__ == "__main__":
    main()

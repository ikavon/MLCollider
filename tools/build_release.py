"""Build the MLCollider installation asset from a verified generic source checkout."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import zipfile

from bundle import SKILL, bundle

ROOT = SKILL.parents[1]


def build(version, output):
    if not re.fullmatch(r"[0-9]+(?:[.][0-9]+){2}(?:-[A-Za-z0-9.-]+)?", version):
        raise ValueError("Expected an explicit version such as 0.4.0-rc.1")
    subprocess.run([sys.executable, ROOT / "tools/verify_workflow.py", "--release"], check=True)
    skill = SKILL
    subprocess.run([sys.executable, skill / "scripts/verify_skill.py"], check=True)
    root = "MLCollider-v" + version
    output.mkdir(parents=True, exist_ok=True)
    path = output / (root + ".zip")
    checksum = path.with_suffix(".zip.sha256")
    if checksum.exists():
        raise FileExistsError(checksum)
    names = ["README.md", "LICENSE", "install.sh",
             "REPRODUCIBILITY.md", "docs/prompts.md", "docs/installation.md", "docs/quickstart.md", "docs/user-manual.md"] + [
        "skills/ml-collider" + "/" + name
        for name in sorted([*bundle.FILES, bundle.LOCK_NAME])]
    with zipfile.ZipFile(path, "x") as archive:
        for name in names:
            source = ROOT / name
            if not source.resolve().is_relative_to(ROOT) or source.is_symlink():
                raise ValueError(name)
            info = zipfile.ZipInfo(root + "/" + name)
            info.create_system = 3
            info.external_attr = (0o100755 if name == "install.sh" else 0o100644) << 16
            archive.writestr(info, source.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() or len(set(archive.namelist())) != len(names):
            raise ValueError("Invalid release archive")
        for name in names:
            if archive.read(root + "/" + name) != (ROOT / name).read_bytes():
                raise ValueError(name)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    checksum.write_bytes(f"{digest}  {path.name}\n".encode())
    print(digest, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    build(options.version, options.output.resolve())

"""Git pre-commit guard against large files.

- Staged file > 50 MB: always rejected, no override.
- Staged file > 10 MB: rejected the first time. Running the *same* commit
  again (same set of large files) is allowed.

Run as a git pre-commit hook (see install_commit_guard.sh) or by hand:
    python scripts/check_staged_files.py
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

MB = 1024 * 1024
WARN = 10 * MB
HARD = 50 * MB


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def main() -> int:
    git_dir = Path(_git("rev-parse", "--absolute-git-dir").strip())
    files = [f for f in _git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").split("\0") if f]

    big: list[tuple[str, int, str]] = []
    for name in files:
        # Size of the staged blob (not the working-tree file).
        blob = _git("ls-files", "-s", "--", name).split()
        if len(blob) < 2:
            continue
        sha = blob[1]
        size = int(_git("cat-file", "-s", sha).strip())
        if size > WARN:
            big.append((name, size, sha))

    ack = git_dir / "large_files_ack"
    if not big:
        ack.unlink(missing_ok=True)
        return 0

    too_big = [b for b in big if b[1] > HARD]
    if too_big:
        print("COMMIT REJECTED: files over 50 MB are never allowed:", file=sys.stderr)
        for name, size, _ in too_big:
            print(f"  {size / MB:7.1f} MB  {name}", file=sys.stderr)
        print("Unstage them (git restore --staged <file>) and add them to .gitignore, "
              "or use Git LFS / external hosting.", file=sys.stderr)
        return 1

    token = hashlib.sha256("\n".join(f"{n}:{s}" for n, _, s in sorted(big)).encode()).hexdigest()
    if ack.exists() and ack.read_text().strip() == token:
        ack.unlink()
        print("Large files (10-50 MB) allowed: commit confirmed.", file=sys.stderr)
        return 0

    ack.write_text(token)
    print("COMMIT REJECTED: files over 10 MB staged:", file=sys.stderr)
    for name, size, _ in big:
        print(f"  {size / MB:7.1f} MB  {name}", file=sys.stderr)
    print("If this is intentional, run the same commit again. Otherwise unstage them.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())

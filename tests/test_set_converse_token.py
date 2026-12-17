"""scripts/set-converse-token: JARVIS_CONVERSE_TOKEN (M10) made, stored in
.env and the pod's Secret, and never printed."""

from __future__ import annotations

import base64
import json
import os
import stat
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts/set-converse-token"


def _run(tmp_path, env_text="api_key=\"x\"\nJARVIS_CONVERSE_TOKEN=\"old\"\n", **extra):
    env_file = tmp_path / ".env"
    env_file.write_text(env_text)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "kubectl.log"
    kubectl = bin_dir / "kubectl"
    # A fake kubectl: records its arguments and any --patch-file's contents.
    kubectl.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> {log}\n'
        'for a in "$@"; do case "$prev" in --patch-file) cat "$a" >> ' + str(log) + '; echo >> ' + str(log) + ';; esac; prev="$a"; done\n'
    )
    kubectl.chmod(kubectl.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}", "JARVIS_ENV_FILE": str(env_file),
           "NO_WAIT": "1", **extra}
    out = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=30)
    return out, env_file, log


def _token(env_file):
    for line in env_file.read_text().splitlines():
        if line.startswith("JARVIS_CONVERSE_TOKEN="):
            return line.split("=", 1)[1].strip('"')
    return None


def test_it_makes_a_token_and_stores_it_in_both_places(tmp_path):
    out, env_file, log = _run(tmp_path)
    assert out.returncode == 0, out.stderr
    token = _token(env_file)
    assert token and token != "old" and len(token) >= 32
    assert 'api_key="x"' in env_file.read_text(), "the other secrets stay"
    assert env_file.read_text().count("JARVIS_CONVERSE_TOKEN=") == 1
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    calls = log.read_text()
    assert "-n jarvis patch secret jarvis-env" in calls
    assert "rollout restart deploy/jarvis-brain" in calls
    patch = json.loads(next(l for l in calls.splitlines() if l.startswith("{")))
    assert base64.b64decode(patch["data"]["JARVIS_CONVERSE_TOKEN"]).decode() == token


def test_the_token_is_never_printed(tmp_path):
    out, env_file, _ = _run(tmp_path)
    token = _token(env_file)
    assert token not in out.stdout and token not in out.stderr


def test_dry_run_changes_nothing(tmp_path):
    out, env_file, log = _run(tmp_path, DRY_RUN="1")
    assert out.returncode == 0, out.stderr
    assert _token(env_file) == "old"
    assert not log.exists()

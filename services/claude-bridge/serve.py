#!/usr/bin/env python3
"""jarvis-claude-bridge — M12: what the skill factory cannot build, a Claude
Code session builds (PRD/milestone-12-claude-code-learns.md).

The brain (the pod, or a dev brain) posts a request the factory declined; this
starts a Claude Code session for it in a herdr terminal, in its own git
worktree and branch, and carries the session's questions to the brain and the
owner's spoken answers back. The session merges into develop and pushes
itself when its tests are green (the owner's decision, 2026-12-15).

    brain, "Authorization: Bearer $JARVIS_BRIDGE_TOKEN":
      POST /jobs                    {what, heard, examples, reason, said, device} -> 201 job
      GET  /jobs                    -> {"jobs": [open jobs]}
      GET  /jobs/<id>/events?after=N&wait=S  -> {"events": [...]}  (long poll)
      POST /jobs/<id>/answer        {qid, text}
      POST /jobs/<id>/cancel        -> {"cancelled": bool}  (the owner called it off)
      POST /jobs/<id>/message       {text, question?} -> {"answered": bool}  (the owner, mid-job)
    the session, "X-Bridge-Key: <its own key>" (owner.py does this):
      POST /jobs/<id>/ask           {text, timeout?} -> {"answer"}  (blocks)
      POST /jobs/<id>/tell          {text}
      POST /jobs/<id>/reply         {text}   (its answer to the owner's question)
      POST /jobs/<id>/done          {text, ok}
      POST /jobs/<id>/stopped       {text}   (the Stop hook)
    GET /healthz

**This file deliberately does not import ``jarvis``**: stdlib only. It runs
on the machine that has Claude Code and herdr, as the owner's user, from the
main checkout:

    JARVIS_BRIDGE_TOKEN=… python3 services/claude-bridge/serve.py --port 8767

(``--env-file .env`` reads the token from the checkout's .env instead; the
systemd unit beside this file does that.)
"""

from __future__ import annotations

import argparse
import hmac
import ipaddress
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

MAX_BODY_BYTES = 64 * 1024
#: what is spoken of a session's message: its first paragraph, this long at most
MAX_SPOKEN_CHARS = 400
#: a long poll waits at most this long
MAX_WAIT_S = 30.0
#: ``owner ask`` waits this long for the owner by default
ASK_TIMEOUT_S = 3600.0
#: the answer typed into a session that is not waiting in ``owner ask``
TYPED_PREFIX = "[JARVIS, from the owner] "
#: the owner's question, typed into a running session: answered with `reply`
QUESTION_PREFIX = "[JARVIS, the owner asks you] "
DAY_S = 86_400.0


class Busy(Exception):
    """A job is running already."""


class Capped(Exception):
    """Today's jobs are used up."""


class Forbidden(Exception):
    """Not this job's key."""


def slug(text: str, n: int = 30) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:n].strip("-") or "skill"


def spoken(text: str) -> str:
    """A session's message as JARVIS says it: the first paragraph, no
    markdown, not too long."""
    para = text.strip().split("\n\n", 1)[0]
    para = re.sub(r"[`*_#>]", "", para)
    para = " ".join(para.split())
    if len(para) > MAX_SPOKEN_CHARS:
        cut = para[:MAX_SPOKEN_CHARS]
        para = cut[: cut.rfind(" ")].rstrip(",;:") + "…" if " " in cut else cut
    return para


def brief(job: dict, repo: Path, note: str = "") -> str:
    """What the session is told. CLAUDE.md is in the worktree; this adds the
    task and the rules of a session nobody is watching."""
    owner = f"python3 {job['worktree']}/services/claude-bridge/owner.py"
    examples = "; ".join(f'"{e}"' for e in job.get("examples", [])) or "none"
    branch = job["branch"]
    return f"""You are working for JARVIS's owner. They asked JARVIS, by voice, to learn to: {job['what']}
They said: "{job['heard']}". Other ways they would ask for it: {examples}.
{_why(job)}
{_said(job)}
Make JARVIS able to do it, in this repository, the way the owner would at the keyboard: a builtin skill, a config key, whatever it takes. CLAUDE.md applies in full: tests first, then the code, the full suite (`python -m pytest`), a dry-run that converses with JARVIS (`python -m jarvis text`), thread counts, and commit as the owner (check `git log -1 --format='%an <%ae>'`). You are in the git worktree {job['worktree']}, on branch {branch}, made from develop. data/ here is a copy: write to it freely. The main checkout is {repo}: do not change it.

The owner is not at a screen. Talk to them only through JARVIS, who speaks in the room they asked from and passes back what they say:
- `{owner} ask "question"` waits for their spoken answer and prints it (empty if none came). One short spoken sentence, as JARVIS would say it to them: no paths, code, URLs or lists. Ask when you need a decision or something only they know (which calendar, an account), not for permission.
- `{owner} tell "progress"`: a short spoken line when there is real progress worth a sentence (you found what you need, the tests are written, it works in the dry-run). Up to about ten in a job; never chatter.
- `{owner} reply "answer"`: your answer to a question the owner asked you (below), in a sentence or two as JARVIS would say it. Then carry on with the work.

The owner can talk to you while you work, through JARVIS. Lines typed into your session that begin "{TYPED_PREFIX.strip()}" are them speaking to you (a correction, an extra wish, an answer): take it into account and carry on; use `{owner} reply` if it needs an acknowledgement or you are unsure what they meant. Lines that begin "{QUESTION_PREFIX.strip()}" are their questions: answer with `{owner} reply` straight away, then carry on. It is a conversation: if their answer to your question is unclear or is itself a question, answer it or ask again with `{owner} ask`.
- `{owner} done "what JARVIS can do now, and how to ask him"` when it is merged; `{owner} done --failed "why, in a sentence"` if it cannot be done.

A secret (a token, a password, a private URL) never goes on a command line, in a commit, in a question or in anything you tell. If one is needed, it goes in .env (the brain's checkout {repo}/.env, and the pod's Secret jarvis-env in namespace jarvis, the way scripts/set-github-token does it); ask the owner where to find it, not what it is.

When the full suite is green and the dry-run works, merge it yourself; the owner has allowed this for these jobs:
  git fetch origin && git checkout -B land-{branch} origin/develop && git merge --no-ff {branch} -m "Merge branch '{branch}': <summary>" && git push origin HEAD:develop
The push deploys the pod. Push to develop only, and never force-push: if the push is refused, fetch and merge again. A change to the cluster's config (the k8s repo, Jarvis/prod/ only) is allowed too: commit and push it there, then apply it. Then say done.
""" + _called(job) + _follows(job) + (f"\n{note.strip()}\n" if note.strip() else "")


def _follows(job: dict) -> str:
    """The job before this one, finished today: what the owner says now may
    be a change to it ("also make it say when the PC is on")."""
    prev = job.get("follows")
    if not prev:
        return ""
    return (f"\nYour previous job for the owner, today, was to learn to: {prev['what']} "
            f"(branch {prev['branch']}, {prev['state']}). It ended with: \"{prev.get('last', '')}\" "
            "If this request changes or adds to that work, start from what is on develop now "
            "(git log --grep the branch name). If it is unrelated, ignore this.\n")


def _why(job: dict) -> str:
    if job.get("direct"):
        return "They asked JARVIS to give it to you; JARVIS's own skill factory has not tried it."
    return f"JARVIS's own skill factory could not build it. It said: {job['reason']}"


def _said(job: dict) -> str:
    """What the owner added when they agreed to hand it over (speech, so it
    may be misheard): "Yes, and tell her to do it through Home Assistant"."""
    said = str(job.get("said") or "").strip()
    if not said:
        return ""
    return (f'When JARVIS offered to hand it to you, they agreed and said: "{said}" '
            f"(transcribed speech, so a word may be misheard). Take it as how they want it done.\n")


def _called(job: dict) -> str:
    """The owner may have given the session a name of its own ("Edith")."""
    name = str(job.get("name") or "").strip()
    if not name or name == "Claude Code":
        return ""
    return (f"\nThe owner calls you {name}: JARVIS introduces what you ask and say with that name, "
            f"so speak as {name} would, and never call yourself Claude Code to them.\n")


class Bridge:
    """The jobs, their events and questions. Thread-safe; every change is
    written to ``state_path`` at once."""

    def __init__(
        self,
        *,
        state_path: Path,
        launcher,
        repo: Path,
        url: str,
        max_per_day: int = 3,
        clock=time.time,
        note: str = "",
    ) -> None:
        #: added to every brief (a rehearsal says so here)
        self.note = note
        self.state_path = Path(state_path)
        self.launcher = launcher
        self.repo = Path(repo)
        self.url = url
        self.max_per_day = max_per_day
        self.clock = clock
        self._cond = threading.Condition()
        #: question ids an ``ask`` call is waiting on, in this process
        self._waiting: dict[str, list] = {}
        self._state = self._load()

    # -- state ----------------------------------------------------------------

    def _load(self) -> dict:
        try:
            state = json.loads(self.state_path.read_text())
        except (OSError, ValueError):
            state = {}
        state.setdefault("jobs", {})
        state.setdefault("started", [])
        return state

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._state, indent=1))
        os.replace(tmp, self.state_path)

    def _event(self, job: dict, kind: str, text: str, **extra) -> dict:
        n = (job["events"][-1]["n"] + 1) if job["events"] else 1
        event = {"n": n, "kind": kind, "text": text, "t": self.clock(), **extra}
        job["events"].append(event)
        self._save()
        self._cond.notify_all()
        return event

    def _job(self, job_id: str) -> dict:
        job = self._state["jobs"].get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def _session(self, job_id: str, key: str) -> dict:
        job = self._job(job_id)
        if not hmac.compare_digest(str(key or ""), job["key"]):
            raise Forbidden(job_id)
        return job

    # -- the brain's side -----------------------------------------------------

    def start(self, request: dict) -> dict:
        what = str(request.get("what", "")).strip()
        if not what:
            raise ValueError("nothing to learn")
        with self._cond:
            if self.open_jobs():
                raise Busy()
            now = self.clock()
            today = [t for t in self._state["started"] if now - t < DAY_S]
            if len(today) >= self.max_per_day:
                raise Capped()
            job_id = secrets.token_hex(4)
            branch = f"learn-{slug(what)}-{job_id[:4]}"
            job = {
                "id": job_id,
                "key": secrets.token_urlsafe(24),
                "what": what,
                "heard": str(request.get("heard", what)),
                "examples": [str(e) for e in request.get("examples", [])][:8],
                "reason": str(request.get("reason", "")),
                "said": str(request.get("said") or "")[:500],
                "direct": bool(request.get("direct")),
                "follows": self._last_today(now) if request.get("follows") else None,
                "device": request.get("device"),
                "name": str(request.get("name") or "Claude Code").strip()[:40] or "Claude Code",
                "branch": branch,
                "worktree": str(self.repo.parent / f"JARVIS-{branch}"),
                "terminal": None,
                "state": "running",
                "created": now,
                "events": [],
                "questions": {},
            }
            self._state["jobs"][job_id] = job
            self._state["started"] = today + [now]
            self._save()
        env = {
            "JARVIS_BRIDGE_URL": self.url,
            "JARVIS_BRIDGE_JOB": job_id,
            "JARVIS_BRIDGE_KEY": job["key"],
        }
        try:
            terminal = self.launcher.launch(job, brief(job, self.repo, self.note), env)
        except Exception as exc:  # noqa: BLE001 — git or herdr said no
            with self._cond:
                job["state"] = "failed"
                self._event(job, "failed", f"Claude Code could not be started: {exc}")
            raise
        with self._cond:
            job["terminal"] = terminal
            self._event(job, "started", f"Claude Code is working on it in {terminal}.")
            return dict(job)

    def _last_today(self, now: float) -> dict | None:
        ended = [j for j in self._state["jobs"].values()
                 if j.get("finished") and now - j["finished"] < DAY_S]
        if not ended:
            return None
        j = max(ended, key=lambda j: j["finished"])
        said = [e for e in j["events"] if e["kind"] in ("done", "failed")]
        return {"id": j["id"], "what": j["what"], "branch": j["branch"], "state": j["state"],
                "last": said[-1]["text"] if said else ""}

    def message(self, job_id: str, text: str, question: bool = False) -> dict:
        """The owner, to the running session (2026-12-25). A question it
        waits on (``ask``, or one its turn ended with) is answered by it;
        anything else is typed in. KeyError: no such running job."""
        text = str(text or "").strip()
        if not text:
            raise ValueError("nothing to say")
        with self._cond:
            job = self._job(job_id)
            if job["state"] != "running":
                raise KeyError(job_id)
            self._event(job, "message", text, question=bool(question))
            # a question of the owner's is no answer to one of its own
            open_qs = [] if question else [
                qid for qid, q in job["questions"].items() if q.get("answer") is None]
            for qid in open_qs:
                job["questions"][qid]["answer"] = text
            waiting = [self._waiting[qid] for qid in open_qs if qid in self._waiting]
            if waiting:
                for box in waiting:
                    box.append(text)
                self._save()
                self._cond.notify_all()
                return {"answered": True}
            if question:
                job["owes_reply"] = True
            self._save()
            terminal = job["terminal"]
        if terminal:
            self.launcher.send(terminal, (QUESTION_PREFIX if question else TYPED_PREFIX) + text)
        return {"answered": bool(open_qs)}

    def job(self, job_id: str) -> dict:
        with self._cond:
            return dict(self._job(job_id))

    def open_jobs(self) -> list[dict]:
        return [j for j in self._state["jobs"].values() if j["state"] == "running"]

    def progress(self) -> dict | None:
        """"How is it getting on?": the running job, else the last one that
        ended today; None when there is neither. What the session last said,
        whether a question waits for the owner or a dialog for a keyboard,
        and what is on its branch so far (the launcher's ``work``)."""
        with self._cond:
            now = self.clock()
            running = self.open_jobs()
            if running:
                job = running[-1]
            else:
                ended = [j for j in self._state["jobs"].values()
                         if j.get("finished") and now - j["finished"] < DAY_S]
                if not ended:
                    return None
                job = max(ended, key=lambda j: j["finished"])
            said = [e for e in job["events"] if e["kind"] in ("progress", "done", "failed")]
            out = {
                "id": job["id"],
                "what": job["what"],
                "name": job.get("name", "Claude Code"),
                "state": job["state"],
                "minutes": int((job.get("finished") or now) - job["created"]) // 60,
                "last": said[-1]["text"] if said else "",
                "waiting": any(q.get("answer") is None for q in job["questions"].values()),
                "blocked": job.get("blocked", ""),
                "work": {},
            }
            if job.get("finished"):
                out["minutes_ago"] = int(now - job["finished"]) // 60
        if out["state"] == "running" and hasattr(self.launcher, "work"):
            try:
                out["work"] = dict(self.launcher.work(job))
            except Exception:  # noqa: BLE001 — git busy: say what is known
                out["work"] = {}
        return out

    def events(self, job_id: str, after: int = 0, wait: float = 0.0) -> list[dict]:
        deadline = time.monotonic() + min(max(0.0, wait), MAX_WAIT_S)
        with self._cond:
            while True:
                got = [e for e in self._job(job_id)["events"] if e["n"] > after]
                left = deadline - time.monotonic()
                if got or left <= 0:
                    return [dict(e) for e in got]
                self._cond.wait(left)

    def answer(self, job_id: str, qid: str, text: str) -> None:
        with self._cond:
            job = self._job(job_id)
            q = job["questions"].get(qid)
            if q is None:
                raise KeyError(qid)
            if q["answer"] is not None:
                return  # answered already (by the other brain): once is enough
            q["answer"] = text
            self._save()
            waiter = self._waiting.get(qid)
            if waiter is not None:
                waiter.append(text)
                self._cond.notify_all()
                return
            terminal = job["terminal"]
        if terminal and job["state"] == "running":
            self.launcher.send(terminal, TYPED_PREFIX + text)

    def cancel(self, job_id: str) -> bool:
        """The owner called it off ("cancel Edith"): the session is stopped
        and the job closed. Its worktree stays if it left changes there, for
        the owner to look at. False if the job had already ended."""
        with self._cond:
            job = self._job(job_id)
            if job["state"] != "running":
                return False
            job["state"] = "cancelled"
            job["finished"] = self.clock()
            # a session waiting in `ask` gets an empty answer and goes on to find itself stopped
            for box in self._waiting.values():
                if not box:
                    box.append("")
            self._event(job, "failed", "The owner cancelled it.")
        if getattr(self.launcher, "close_later", False):
            threading.Thread(target=self._close, args=(job,), name="bridge-close", daemon=True).start()
        else:
            self._close(job)
        return True

    # -- the session's side ---------------------------------------------------

    def ask(self, job_id: str, key: str, text: str, timeout: float = ASK_TIMEOUT_S) -> str:
        with self._cond:
            job = self._session(job_id, key)
            qid = secrets.token_hex(4)
            job["questions"][qid] = {"source": "ask", "answer": None}
            box: list = []
            self._waiting[qid] = box
            self._event(job, "question", spoken(text), qid=qid)
            deadline = time.monotonic() + timeout
            try:
                while not box:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return ""
                    self._cond.wait(left)
                return box[0]
            finally:
                self._waiting.pop(qid, None)

    def reply(self, job_id: str, key: str, text: str) -> None:
        with self._cond:
            job = self._session(job_id, key)
            job["owes_reply"] = False
            self._event(job, "reply", spoken(text))

    def tell(self, job_id: str, key: str, text: str) -> None:
        with self._cond:
            job = self._session(job_id, key)
            self._event(job, "progress", spoken(text))

    def done(self, job_id: str, key: str, *, ok: bool, text: str) -> None:
        with self._cond:
            job = self._session(job_id, key)
            if job["state"] != "running":
                return
            job["state"] = "done" if ok else "failed"
            job["finished"] = self.clock()
            self._event(job, "done" if ok else "failed", spoken(text))
        if getattr(self.launcher, "close_later", False):
            # the session's own `owner done` call must get its reply first
            threading.Thread(target=self._close, args=(job,), name="bridge-close", daemon=True).start()
        else:
            self._close(job)

    def _close(self, job: dict) -> None:
        try:
            clean = self.launcher.close(job)
        except Exception:  # noqa: BLE001
            clean = False
        if not clean:
            with self._cond:
                job["left"] = job["worktree"]
                self._save()

    # -- the watchdog -----------------------------------------------------------

    def watch_once(self) -> None:
        """A session nobody is watching can stop where only a keyboard helps
        (a dialog) or end without saying done: either is said, not waited on."""
        for job in list(self.open_jobs()):
            terminal = job.get("terminal")
            if not terminal:
                continue
            try:
                st = self.launcher.status(terminal)
            except Exception:  # noqa: BLE001 — herdr busy: next round
                continue
            with self._cond:
                if job["state"] != "running":
                    continue
                if not st.get("live", True):
                    job["state"] = "failed"
                    self._event(job, "failed", "The Claude Code session ended before it finished.")
                    continue
                blocked = st.get("blocked") or ""
                if blocked and job.get("blocked") != blocked:
                    self._event(job, "progress",
                                f"I am stuck at a prompt on my screen: {blocked}. "
                                "I need someone at the keyboard.")
                job["blocked"] = blocked
                self._save()

    def watch(self, every_s: float = 30.0, stop: threading.Event | None = None) -> None:
        stop = stop or threading.Event()
        while not stop.wait(every_s):
            self.watch_once()

    def stopped(self, job_id: str, key: str, text: str) -> None:
        """The session ended a turn. Still running and not waiting in
        ``ask``: whatever it said is a question to the owner."""
        with self._cond:
            job = self._session(job_id, key)
            said = spoken(text)
            if job["state"] != "running" or not said:
                return
            if job.get("owes_reply"):
                # it answered the owner's question in prose and stopped
                job["owes_reply"] = False
                self._event(job, "reply", said)
                return
            qid = secrets.token_hex(4)
            job["questions"][qid] = {"source": "stopped", "answer": None}
            self._event(job, "question", said, qid=qid)


# -- herdr + git -----------------------------------------------------------------------------

class HcLauncher:
    """The real launcher: a worktree from origin/develop, the per-machine
    files linked, data/ copied (models hard-linked), Claude Code in a herdr
    terminal."""

    #: close after ``done`` returns, so the session's own call is not cut off
    close_later = True

    def __init__(self, repo: Path, python: str = sys.executable, claude: str = "claude") -> None:
        self.repo = Path(repo)
        self.python = python
        self.claude = claude

    def _run(self, *argv: str, cwd: Path | None = None) -> str:
        out = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=600)
        if out.returncode != 0:
            raise RuntimeError(f"{argv[0]} {argv[1]}: {out.stderr.strip()[:300]}")
        return out.stdout

    def prepare(self, job: dict) -> Path:
        wt = Path(job["worktree"])
        self._run("git", "-C", str(self.repo), "fetch", "-q", "origin", "develop")
        self._run("git", "-C", str(self.repo), "worktree", "add", "-q", "-b", job["branch"],
                  str(wt), "origin/develop")
        for name in (".env", "config.toml", ".venv"):
            if (self.repo / name).exists():
                (wt / name).symlink_to(self.repo / name)
        data, ours = self.repo / "data", wt / "data"
        ours.mkdir()
        for name in ("models", "hf-cache"):  # big, and replaced, never rewritten, in place
            if (data / name).exists():
                try:
                    self._run("cp", "-al", str(data / name), str(ours / name))
                except RuntimeError:  # another filesystem: hard links cannot cross it
                    shutil.rmtree(ours / name, ignore_errors=True)
                    shutil.copytree(data / name, ours / name, symlinks=True)
        for name in ("skills", "learning", "remote"):
            if (data / name).exists():
                shutil.copytree(data / name, ours / name, symlinks=True)
        return wt

    def launch(self, job: dict, brief: str, env: dict) -> str:
        wt = self.prepare(job)
        hook = f"{shlex.quote(self.python)} {shlex.quote(str(wt / 'services/claude-bridge/owner.py'))} hook"
        settings = json.dumps({"hooks": {"Stop": [{"hooks": [{"type": "command", "command": hook}]}]}})
        argv = [
            "hc", "run", "--bg", "--json", "--no-parent", "--outlive-parent",
            "--name", job["branch"][:32], "--label", "jarvis=learn", "--cwd", str(wt),
            "env", *(f"{k}={v}" for k, v in env.items()),
            self.claude, "--permission-mode", "bypassPermissions", "--settings", settings,
            "-n", f"JARVIS learns: {job['what']}"[:60], brief,
        ]
        out = self._run(*argv)
        return json.loads(out)["address"]

    def send(self, terminal: str, text: str) -> None:
        self._run("hc", "send", terminal, text)

    def status(self, terminal: str) -> dict:
        """live: the terminal still runs; blocked: what a dialog asks, if one does."""
        out = subprocess.run(["hc", "get", terminal], capture_output=True, text=True, timeout=30)
        if out.returncode != 0:
            return {"live": False, "blocked": ""}
        d = json.loads(out.stdout)
        if d.get("exit_code") is not None or d.get("state") not in (None, "live"):
            return {"live": False, "blocked": ""}
        st = d.get("status") or {}
        return {"live": True, "blocked": st.get("msg", "") if st.get("state") == "blocked" else ""}

    def work(self, job: dict) -> dict:
        """What the session has on its branch: commits past develop, the last
        one's subject, and files changed but not committed."""
        wt = job["worktree"]
        git = ["git", "-C", wt]
        log = subprocess.run(git + ["log", "--format=%s", "origin/develop..HEAD"],
                             capture_output=True, text=True, timeout=30)
        status = subprocess.run(git + ["status", "--porcelain"], capture_output=True, text=True, timeout=30)
        if log.returncode != 0 or status.returncode != 0:
            raise RuntimeError("git could not say")
        subjects = [s for s in log.stdout.splitlines() if s.strip()]
        return {"commits": len(subjects), "last_commit": subjects[0] if subjects else "",
                "changed": len([s for s in status.stdout.splitlines() if s.strip()])}

    def close(self, job: dict) -> bool:
        time.sleep(5)  # let `owner done` print and the session finish its turn
        if job.get("terminal"):
            subprocess.run(["hc", "kill", job["terminal"]], capture_output=True, timeout=30)
        wt = job["worktree"]
        gone = subprocess.run(["git", "-C", str(self.repo), "worktree", "remove", wt],
                              capture_output=True, timeout=60).returncode == 0
        if gone:
            subprocess.run(["git", "-C", str(self.repo), "branch", "-d", job["branch"]],
                           capture_output=True, timeout=30)
            subprocess.run(["git", "-C", str(self.repo), "branch", "-D", f"land-{job['branch']}"],
                           capture_output=True, timeout=30)
        return gone


# -- HTTP ------------------------------------------------------------------------------------

def peer_allow(networks) -> "callable":
    """Who may connect at all: this machine, and the networks named (the
    cluster's pods, 10.42.0.0/16). Checked before the token: the bridge
    starts Claude Code, so nobody else on the LAN gets even that far. A
    mistyped network stops the bridge rather than quietly allowing less."""
    nets = [ipaddress.ip_network(n.strip(), strict=False) for n in networks if n.strip()]

    def allowed(host: str) -> bool:
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            return False
        if addr.is_loopback:
            return True
        if getattr(addr, "ipv4_mapped", None):
            addr = addr.ipv4_mapped
        return any(addr in n for n in nets)

    return allowed


def make_server(bridge: Bridge, host: str, port: int, *, token: str, allow=None) -> ThreadingHTTPServer:
    if not token:
        raise ValueError("no JARVIS_BRIDGE_TOKEN: the bridge starts Claude Code, it needs one")
    allow = allow or peer_allow([])

    class Handler(BaseHTTPRequestHandler):
        server_version = "jarvis-claude-bridge"

        def log_message(self, fmt, *args):  # no request lines: they carry nothing useful
            pass

        def _reply(self, status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY_BYTES:
                raise ValueError("body too large")
            raw = self.rfile.read(n) if n else b"{}"
            body = json.loads(raw or b"{}")
            if not isinstance(body, dict):
                raise ValueError("not an object")
            return body

        def _brain(self) -> bool:
            got = self.headers.get("Authorization", "")
            if hmac.compare_digest(got, f"Bearer {token}"):
                return True
            self._reply(401, {"error": "unauthorized"})
            return False

        def _route(self, method: str) -> None:
            if not allow(self.client_address[0]):
                return self._reply(403, {"error": "not from here"})
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            try:
                if parts == ["healthz"]:
                    return self._reply(200, {"ok": True, "open": len(bridge.open_jobs())})
                if parts == ["progress"]:
                    if self._brain():
                        self._reply(200, {"job": bridge.progress()})
                    return None
                if parts[:1] != ["jobs"]:
                    return self._reply(404, {"error": "not found"})
                session = len(parts) == 3 and parts[2] in ("ask", "tell", "reply", "done", "stopped")
                if session:
                    key = self.headers.get("X-Bridge-Key", "")
                    body = self._body()
                    job_id, what = parts[1], parts[2]
                    text = str(body.get("text", ""))
                    if what == "ask":
                        timeout = min(float(body.get("timeout", ASK_TIMEOUT_S)), ASK_TIMEOUT_S)
                        return self._reply(200, {"answer": bridge.ask(job_id, key, text, timeout)})
                    if what == "tell":
                        bridge.tell(job_id, key, text)
                    elif what == "reply":
                        bridge.reply(job_id, key, text)
                    elif what == "done":
                        bridge.done(job_id, key, ok=bool(body.get("ok", True)), text=text)
                    else:
                        bridge.stopped(job_id, key, text)
                    return self._reply(200, {"ok": True})
                if not self._brain():
                    return None
                if method == "POST" and len(parts) == 1:
                    job = bridge.start(self._body())
                    return self._reply(201, _public(job))
                if method == "GET" and len(parts) == 1:
                    return self._reply(200, {"jobs": [_public(j) for j in bridge.open_jobs()]})
                if method == "GET" and len(parts) == 3 and parts[2] == "events":
                    q = parse_qs(url.query)
                    after = int(q.get("after", ["0"])[0])
                    wait = float(q.get("wait", ["0"])[0])
                    return self._reply(200, {"events": bridge.events(parts[1], after, wait)})
                if method == "POST" and len(parts) == 3 and parts[2] == "cancel":
                    return self._reply(200, {"cancelled": bridge.cancel(parts[1])})
                if method == "POST" and len(parts) == 3 and parts[2] == "message":
                    body = self._body()
                    return self._reply(200, bridge.message(
                        parts[1], str(body.get("text", "")), bool(body.get("question"))))
                if method == "POST" and len(parts) == 3 and parts[2] == "answer":
                    body = self._body()
                    bridge.answer(parts[1], str(body.get("qid", "")), str(body.get("text", "")))
                    return self._reply(200, {"ok": True})
                return self._reply(404, {"error": "not found"})
            except Busy:
                return self._reply(409, {"error": "a job is running"})
            except Capped:
                return self._reply(429, {"error": "today's jobs are used up"})
            except Forbidden:
                return self._reply(403, {"error": "not this job's key"})
            except KeyError:
                return self._reply(404, {"error": "no such job or question"})
            except (ValueError, TypeError) as exc:
                return self._reply(400, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                return self._reply(500, {"error": str(exc)[:300]})

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def _public(job: dict) -> dict:
    """A job as the brain sees it: never the session's key."""
    return {k: v for k, v in job.items() if k not in ("key", "questions", "events")}


def _env_file(path: Path) -> dict:
    out = {}
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip("'\"")
    except OSError:
        pass
    return out


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parent.parent.parent
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--repo", type=Path, default=repo)
    p.add_argument("--state", type=Path,
                   default=Path.home() / ".local/state/jarvis-bridge/jobs.json")
    p.add_argument("--max-per-day", type=int, default=3)
    p.add_argument("--env-file", type=Path, default=None)
    p.add_argument("--allow", action="append", default=[], metavar="CIDR",
                   help="a network that may connect (repeatable); this machine always may")
    p.add_argument("--brief-note", default="", help="added to every session's brief")
    p.add_argument("--python", default=sys.executable,
                   help="the python the session's Stop hook runs with")
    args = p.parse_args(argv)
    token = os.environ.get("JARVIS_BRIDGE_TOKEN") or (
        _env_file(args.env_file).get("JARVIS_BRIDGE_TOKEN") if args.env_file else "")
    url = f"http://127.0.0.1:{args.port}"
    bridge = Bridge(state_path=args.state, launcher=HcLauncher(args.repo, args.python),
                    repo=args.repo, url=url, max_per_day=args.max_per_day,
                    note=args.brief_note)
    server = make_server(bridge, args.host, args.port, token=token or "",
                         allow=peer_allow(args.allow))
    threading.Thread(target=bridge.watch, name="bridge-watch", daemon=True).start()
    print(f"jarvis-claude-bridge on {args.host}:{args.port}, repo {args.repo}, "
          f"from this machine and {', '.join(args.allow) or 'nowhere else'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

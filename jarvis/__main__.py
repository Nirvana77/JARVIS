"""``python -m jarvis`` — the entry point for the rebuilt assistant.

    python -m jarvis                 run the voice loop
    python -m jarvis --debug         run with verbose logging + barge-in diagnostics
    python -m jarvis mic             live microphone level meter (tune the VAD)
    python -m jarvis --selftest      load NLU + persona, list skills, exit 0
    python -m jarvis models pull     download whisper + Piper voice, warm fastembed
    python -m jarvis nlu rebuild     rebuild the corpus and retrain the NLU head
    python -m jarvis text            real pipeline, no mic/wake-word/STT/speaker —
                                      type lines or pipe them in; --script FILE
                                      reads a scripted conversation from a file
    python -m jarvis serve           M3: the brain — NLU/skills/persona plus the
                                      jarvis-whisper and jarvis-voder services,
                                      waiting for an edge over WebSocket
    python -m jarvis edge            M3: the audio satellite — a mic, a speaker
                                      and a socket. No models, nothing heavy.
    python -m jarvis learning        M7: what JARVIS learned — status, log
                                      [--since 2d], phrasings, undo ID, enable SKILL
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import warnings

from jarvis.config import load_config


def _app():
    """``jarvis.app`` imports the whole brain (fastembed, faster-whisper,
    Piper). Imported *here*, not at module scope, so ``python -m jarvis edge``
    starts on a Pi that has none of it — M3 decision 1."""
    try:
        from jarvis import app
    except ModuleNotFoundError as exc:  # wrong interpreter / deps not installed
        sys.exit(
            f"error: {exc.name} is missing — you're not on the project venv.\n"
            f"  run './jarvis-run {' '.join(sys.argv[1:])}'  (uses ./.venv automatically)\n"
            f"  or:  source .venv/bin/activate  &&  python -m jarvis ..."
        )
    return app

# Expected, noisy third-party chatter on a CPU-only / no-token box.
warnings.filterwarnings("ignore", message=r".*CUDAExecutionProvider.*")
warnings.filterwarnings("ignore", message=r".*unauthenticated requests to the HF Hub.*")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="jarvis", description=__doc__)
    parser.add_argument("--selftest", action="store_true", help="check the setup and exit")
    parser.add_argument("-v", "--verbose", action="store_true", help="INFO logging")
    parser.add_argument(
        "--debug", action="store_true", help="DEBUG logging + barge-in diagnostics"
    )
    sub = parser.add_subparsers(dest="command")
    models = sub.add_parser("models", help="model management")
    models.add_argument("op", choices=["pull"])
    nlu = sub.add_parser("nlu", help="NLU model management")
    nlu.add_argument("op", choices=["rebuild"])
    knowledge = sub.add_parser("knowledge", help="the knowledge base: index the docs folder, or list it")
    knowledge.add_argument("op", choices=["scan", "status"])
    sub.add_parser("mic", help="live microphone level meter")
    text = sub.add_parser(
        "text", help="real pipeline, text in/out — no mic/wake-word/STT/speaker"
    )
    text.add_argument(
        "--script", help="read a scripted conversation from this file instead of stdin"
    )
    sub.add_parser("serve", help="M3: run the brain, waiting for an audio edge")
    notify = sub.add_parser(
        "notify", help="show a notification on the watch, through the running brain"
    )
    notify.add_argument("text", nargs="+", help="what to show")
    notify.add_argument("--device-id", help="which edge (default: the one with notify)")
    pair = sub.add_parser("pair", help="approve a device: the 6-digit code it shows")
    pair.add_argument("code", nargs="+", help="e.g. 482913 or 482 913")
    devs = sub.add_parser("devices", help="the devices that may connect")
    devs.add_argument("--remove", metavar="ID", help="revoke a paired device's token")
    power = sub.add_parser(
        "power", help="fetch the watch's power log through the running brain, and read it"
    )
    power.add_argument("--day", help="YYYY-MM-DD (default: today)")
    power.add_argument("--no-fetch", action="store_true", help="read what the brain already has")
    learning = sub.add_parser("learning", help="M7: what JARVIS learned, and undoing it")
    learning.add_argument(
        "op", nargs="?", default="status",
        choices=["status", "log", "phrasings", "undo", "enable"],
    )
    learning.add_argument("arg", nargs="?", help="undo: a phrasing id; enable: a skill name")
    learning.add_argument("--since", help="log: 2d, or a date (default: the last day)")
    learning.add_argument("--device", help="log: one device's turns")
    mentor = sub.add_parser("mentor", help="experimental: JARVIS and Edith learning from each other")
    mentor.add_argument("op", choices=["start", "digest", "ask", "skills", "examples", "teach",
                                       "tell", "unlearn", "dispute", "apply", "revoke", "remember", "notes", "log", "lessons", "report"])
    mentor.add_argument("args", nargs="*")
    mentor.add_argument("--days", type=int, default=7)
    mentor.add_argument("--why", default="")
    mentor.add_argument("--session")
    edge = sub.add_parser("edge", help="M3: run the audio satellite (mic + speaker only)")
    edge.add_argument("--server", help="override [edge] server_url")
    edge.add_argument("--device-id", help="override [edge] device_id")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    level = (
        logging.DEBUG if args.debug
        else logging.INFO if args.verbose
        else logging.WARNING
    )
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    config = load_config()
    if config.hf_token:  # make sure every HF client sees it, under either name
        os.environ.setdefault("HF_TOKEN", config.hf_token)
        os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", config.hf_token)

    if args.command == "edge":
        # Before `_app()`: the edge's whole point is that it never imports the
        # brain. `jarvis.remote.edge` pulls in numpy, sounddevice and
        # websockets, and nothing else.
        from dataclasses import replace

        from jarvis.remote.edge import run_edge

        overrides = {}
        if args.server:
            overrides["server_url"] = args.server
        if args.device_id:
            overrides["device_id"] = args.device_id
        if overrides:
            config = replace(config, edge=replace(config.edge, **overrides))
        return run_edge(config)

    if args.command == "mentor":
        from jarvis.mentor import cli as mentor_cli

        return mentor_cli.run(config, args.op, args.args, days=args.days, why=args.why,
                              session=args.session)

    if args.command == "learning":
        # files only: no model, nothing heavy, safe beside a running brain
        from jarvis.learning import cli as learning_cli

        return learning_cli.run(
            config, args.op, arg=args.arg, since=args.since, device=args.device
        )

    app = _app()
    if args.selftest:
        return app.selftest(config)
    if args.command == "models":
        return app.models_pull(config)
    if args.command == "nlu":
        return app.nlu_rebuild(config)
    if args.command == "knowledge":
        return app.knowledge_command(config, args.op)
    if args.command == "mic":
        return app.mic_meter(config)
    if args.command == "text":
        return app.run_text_mode(config, script_path=args.script)
    if args.command == "serve":
        return app.run_server_mode(config)
    if args.command == "notify":
        return app.notify(config, " ".join(args.text), args.device_id)
    if args.command == "pair":
        return app.pair(config, "".join(args.code))
    if args.command == "devices":
        return app.devices(config, args.remove)
    if args.command == "power":
        return app.power(config, args.day, fetch=not args.no_fetch)

    try:
        orchestrator = app.build_orchestrator(config)
        extras = []
        if config.capture.barge_in:
            extras.append("voice barge-in on")
        msg = f' ({", ".join(extras)})' if extras else ""
        print(
            f"JARVIS ready — persona '{config.persona.active}', "
            f'say "hey jarvis"{msg}. Ctrl-C to quit.',
            flush=True,
        )
        asyncio.run(orchestrator.run())
    except KeyboardInterrupt:
        # heavy models load eagerly at startup now, so nothing long-running is
        # stuck in a worker thread here — a normal shutdown is clean.
        print("\nShutting down.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

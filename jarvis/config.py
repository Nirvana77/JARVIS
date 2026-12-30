"""Load ``config.toml`` (+ ``.env`` for secrets) into a frozen ``Config``.

``config.toml`` holds every non-secret knob. ``.env`` holds only secrets and is
loaded so ``os.getenv`` sees them elsewhere; nothing here reads the API key.

Two environment variables still override the file, as they did in the 2024 code:
``JARVIS_PERSONA`` (beats ``[persona].active``) and ``language`` (beats
``[general].language``).
"""

from __future__ import annotations

import logging
import os
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # .env holds only secrets; M1 needs none
    def load_dotenv(*_a, **_k) -> bool:  # type: ignore[misc]
        # Not silent: on the M11 laptop this made an edge with a perfectly
        # good .env say "no JARVIS_EDGE_TOKEN in .env" (python-dotenv was
        # missing from requirements-edge.txt).
        if Path(".env").is_file():
            logging.getLogger(__name__).warning(
                "python-dotenv is not installed, so .env is NOT read "
                "(pip install python-dotenv)"
            )
        return False

# Repo root = parent of this package directory. Paths in config.toml are
# resolved against the current working directory first (CLAUDE.md: "always run
# from the repo root"), then against this as a fallback.
log = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG_NAME = "config.toml"


@dataclass(frozen=True)
class GeneralConfig:
    language: str = "en"
    #: an IANA zone ("Europe/Stockholm") for what "now" is: the clock skill,
    #: the reasoner's prompt, ``ctx.now()``. "" is the machine's own, which
    #: on the owner's brain and pod is UTC
    timezone: str = ""


@dataclass(frozen=True)
class PersonaConfig:
    active: str = "jarvis"
    #: Thinking aloud (the owner, 2026-12-14): no answer this long into a
    #: turn, and JARVIS says an opening line about the request while the work
    #: goes on; 0 turns all of it off ...
    ack_after_s: float = 0.4
    #: ... a remark in the persona's voice and humour, written by the local
    #: reasoner in parallel with the work. The owner: it must be written fast,
    #: this long at most from the start of the turn; otherwise the plain
    #: ``thinking`` line. (How long it takes to *say* is not limited.) ...
    ack_timeout_s: float = 1.5
    #: ... and then a short line after every this long of silence, until the
    #: answer is ready (0: only the opening line)
    still_every_s: float = 3.0


@dataclass(frozen=True)
class WakeConfig:
    model: str = "hey_jarvis"
    threshold: float = 0.5


@dataclass(frozen=True)
class CaptureConfig:
    sample_rate: int = 16000
    frame_ms: int = 80
    window_timeout_s: float = 8.0
    silence_s: float = 1.0
    #: after a command, keep listening this long for a follow-up (no wake word)
    #: before announcing standby
    follow_up_s: float = 10.0
    #: EXTRA (off by default, needs per-mic tuning): voice barge-in — a fresh
    #: sentence spoken while a command is being transcribed abandons that
    #: transcription and becomes the new command. Not part of the core loop.
    barge_in: bool = False
    #: a barge-in needs this much sustained speech before it fires (noise filter)
    barge_in_min_speech_s: float = 0.6
    #: absolute RMS threshold for barge-in speech detection; 0 = auto-calibrate.
    #: set this from `python -m jarvis mic` if auto-calibration misjudges your mic
    barge_in_threshold: float = 0.0
    #: press Enter in the terminal to cancel the current listen / transcription
    allow_interrupt: bool = True
    #: absolute RMS threshold the *main* utterance recorder uses instead of
    #: auto-calibrating; 0 = auto-calibrate. Set this from `python -m jarvis
    #: mic` if commands are getting cut short / transcribed as nonsense near
    #: the end — auto-calibration can mistake your own loud opening words for
    #: the noise floor if you start talking immediately after the wake word.
    vad_threshold: float = 0.0
    #: PortAudio input device (index or name, see `python -m sounddevice`);
    #: None = the system default input
    device: int | str | None = None
    #: PipeWire source node to record from (`pactl list short sources`);
    #: "" = none. Takes precedence over `device`.
    pipewire_node: str = ""

    @property
    def frame_samples(self) -> int:
        return int(self.sample_rate * self.frame_ms / 1000)


@dataclass(frozen=True)
class STTConfig:
    # ".en" models beat the multilingual ones for English at the same size/speed
    model: str = "medium.en"
    compute_type: str = "int8"
    device: str = "cpu"
    language: str = "en"


@dataclass(frozen=True)
class TTSConfig:
    voice: str = "en_GB-alan-medium"
    #: PipeWire sink node to play through (`pactl list short sinks`); "" = default
    pipewire_node: str = ""


@dataclass(frozen=True)
class NLUConfig:
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    threshold: float = 0.35
    #: min cosine similarity to any training phrase; below this -> "unknown"
    similarity_floor: float = 0.30
    #: teach/edit_skill/revert_skill launch a whole multi-turn dialog (and
    #: revert_skill mutates a skill's live code) — a wrong guess there costs
    #: far more than a wrong guess on an ordinary skill, so they need a
    #: higher bar than the general "unknown" cutoff above before JARVIS
    #: commits to one instead of just saying it didn't catch the command.
    meta_action_threshold: float = 0.6
    #: M4.5: "set a timer for five minutes and find my watch" — run each half
    #: when each half is, on its own, a confident command (nlu/compound.py)
    compound: bool = True


@dataclass(frozen=True)
class ReasonerConfig:
    enabled: bool = True
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:3b"
    #: M4: before "didn't catch that", ask the reasoner whether the transcript
    #: is a mishearing of a known command, and confirm its guess by voice
    correct_misheard: bool = True
    #: the user is waiting in silence while it guesses; past this, give up
    #: and say the plain line (a reasoner that failed here is not asked to
    #: plan or answer the same turn)
    guess_timeout_s: float = 8.0
    #: M4.5: when no command fits and it was not a mishearing, let the
    #: reasoner answer in the persona's voice ...
    answer_questions: bool = True
    #: ... or re-say the request as commands, which are classified by the real
    #: NLU and confirmed by voice before any of them runs
    plan_commands: bool = True
    reason_timeout_s: float = 15.0
    #: The owner, 2026-12-14: a turn answers within this long of its first
    #: words reaching the brain. Every Ollama call in the turn (the guess,
    #: reasoning, the persona's rewrite, a skill's ``ctx.llm``) gets only what
    #: is left of it; out of time, the plain line is said
    answer_within_s: float = 10.0
    #: M7: Ollama's ``think``. Off: a qwen3-class model would otherwise reason
    #: before every reply and blow ``guess_timeout_s``
    think: bool = False


@dataclass(frozen=True)
class MemoryConfig:
    """M4.5: per-device memory (``jarvis/core/memory.py``)."""

    #: exchanges kept per device, in RAM
    turns: int = 8
    #: ... and dropped after this long without one
    idle_forget_s: float = 900.0
    #: lasting facts kept per device, in ``<data>/memory/<device>.json``
    max_facts: int = 200


@dataclass(frozen=True)
class FactoryConfig:
    """M2: the Claude-backed skill factory. The API key/workspace id are
    secrets and stay in ``.env`` — see ``Config.anthropic_api_key`` /
    ``Config.anthropic_workspace_id``."""

    model: str = "claude-opus-5"
    sandbox_timeout_s: float = 10.0
    sandbox_mem_mb: int = 512
    sandbox_cpu_s: int = 5
    #: generate → validate → sandbox is retried this many times, feeding the
    #: previous attempt's error (validation message or sandbox stderr) back
    #: to Claude as feedback, before the job gives up and tells the user it's
    #: setting the skill aside.
    max_generate_attempts: int = 5


@dataclass(frozen=True)
class LearningConfig:
    """M7: learning from every turn (``jarvis/learning/``,
    ``PRD/milestone-7-learn-from-every-turn.md``)."""

    #: learn phrasings, build skills and repair them. Off: turns are still
    #: logged, nothing is learned (the dev brain, beside the pod that learns)
    enabled: bool = True
    #: the interaction log, ``<data>/interactions/<device>/<day>.jsonl``
    log: bool = True
    keep_days: int = 365
    #: a skill that ran at a confidence under this, and was not corrected,
    #: teaches the classifier the words it was asked with
    learn_below: float = 0.5
    #: "unknown", but the best guess is within this of ``nlu.threshold``:
    #: ask "Did you mean …?" even with no reasoner
    confirm_margin: float = 0.1
    #: learned phrasings kept per label; the oldest goes first
    max_per_label: int = 50
    #: retrain once this many phrasings are waiting ...
    retrain_after: int = 5
    #: ... or once the newest of fewer has waited this long
    retrain_idle_s: float = 600.0
    #: "idle": say what was learned at the next idle point; "never": log only
    announce: str = "idle"
    #: how long after a skill ran "no, I meant …" corrects it
    correction_window_s: float = 60.0
    #: the reasoner calls a request a new capability: build it, keep it
    auto_build: bool = True
    #: grant a built skill's network/file/edge permissions without asking.
    #: Off: such a skill still waits for a spoken yes
    auto_permissions: bool = False
    max_builds_per_day: int = 5
    #: a learned skill raised: rewrite it in the background
    auto_repair: bool = True
    max_repairs_per_skill_per_day: int = 2
    #: M8: a rewrite JARVIS made of its own skill is watched for this many
    #: uses; a failure, or a correction, in them puts the previous version back
    probation_calls: int = 5
    #: M8: where JARVIS commits the rewrites it keeps (needs JARVIS_GITHUB_TOKEN)
    publish_repo: str = "Nirvana77/JARVIS"
    publish_branch: str = "jarvis/self"
    publish_base: str = "develop"


@dataclass(frozen=True)
class KnowledgeConfig:
    """M5: the local knowledge base — documents in ``docs_dir`` and spoken
    facts, embedded into ``data/knowledge/kb.sqlite``. Claude is never involved
    in answering from it."""

    enabled: bool = True
    #: `.txt` / `.md` / `.pdf` files here are indexed at startup and re-scanned
    #: every `scan_interval_s`. Not created until something is written to it.
    docs_dir: str = "~/jarvis/knowledge"
    scan_interval_s: float = 60.0
    #: chunks handed to the reasoner to compose an answer from
    top_k: int = 4
    #: cosine similarity below which a chunk is not an answer at all
    min_score: float = 0.48
    #: the higher bar a chunk must clear to answer a "what is ..." that would
    #: otherwise go to Wikipedia — a loosely related note must not win there
    search_min_score: float = 0.6
    #: chunk size and the overlap carried between neighbours, in characters
    chunk_chars: int = 800
    chunk_overlap: int = 100

    @property
    def docs_path(self) -> Path:
        path = Path(self.docs_dir).expanduser()
        return path if path.is_absolute() else (_REPO_ROOT / path).resolve()


@dataclass(frozen=True)
class ServerConfig:
    """M3: ``python -m jarvis serve`` — the brain's WebSocket listener.

    The link is assumed to be on the public internet, so TLS is required: either
    ``tls_cert``/``tls_key`` are set, or the brain listens on loopback behind a
    TLS-terminating reverse proxy. A non-loopback bind without TLS is refused
    unless ``allow_insecure`` (LAN/dev only, and it logs a loud warning).
    """

    host: str = "0.0.0.0"
    port: int = 8765
    tls_cert: str = ""
    tls_key: str = ""
    allow_insecure: bool = False
    #: WebSocket frame ceiling. Above `protocol.MAX_AUDIO_BASE64`, so the two
    #: limits cannot disagree about which one refused a segment.
    max_size: int = 4 * 1024 * 1024
    #: keepalive; a peer that stops answering is dropped (mobile/Wi-Fi failure)
    ping_interval_s: float = 20.0
    #: a connection that has not said `hello` by then is closed with 4002
    hello_timeout_s: float = 10.0
    #: Header naming the real client when something terminates TLS in front of
    #: the brain — ``"CF-Connecting-IP"`` for a Cloudflare Tunnel,
    #: ``"X-Forwarded-For"`` for most reverse proxies. Empty = trust nothing.
    #:
    #: It exists because every connection through a tunnel arrives from
    #: 127.0.0.1, and the auth backoff keyed on that cannot tell the Pi in the
    #: hall from somebody hammering the public hostname — so a stranger's failed
    #: guesses would lock out the real edge. The header is believed **only when
    #: the connection itself came from loopback**, i.e. from a proxy on this
    #: machine; from anywhere else it is just somebody's claim about themselves.
    trusted_proxy_header: str = ""
    #: Addresses or CIDRs whose ``trusted_proxy_header`` is also believed, on
    #: top of loopback — for a proxy that is *not* on this machine's loopback:
    #: ``cloudflared`` in Docker (it reaches the brain over the bridge, e.g.
    #: ``172.16.0.0/12``), or a proxy on another host on the LAN.
    #:
    #: Everything inside these ranges can claim to be any client, so keep them
    #: as narrow as the deployment allows — the proxy's own address, not its
    #: whole subnet, wherever that is knowable.
    trusted_proxy_peers: tuple[str, ...] = ()

    def trusted_networks(self) -> list:
        """``trusted_proxy_peers`` parsed. Raises ``ValueError`` naming the bad
        entry: a typo here means the backoff quietly stops telling clients
        apart, which is precisely the failure nobody notices."""
        import ipaddress

        out = []
        for entry in self.trusted_proxy_peers:
            try:
                out.append(ipaddress.ip_network(str(entry), strict=False))
            except ValueError as exc:
                raise ValueError(
                    f"config.toml [server] trusted_proxy_peers: {entry!r} is not "
                    f"an IP address or CIDR ({exc})"
                ) from exc
        return out

    @property
    def tls_enabled(self) -> bool:
        return bool(self.tls_cert and self.tls_key)


@dataclass(frozen=True)
class WhisperConfig:
    """M3: the brain's client for the warm ``jarvis-whisper`` service.
    ``url = "off"`` gives a ``NullTranscriber`` — one code path, always."""

    url: str = "http://127.0.0.1:3461"
    timeout_s: float = 20.0
    #: `serve` starts the service itself unless something already answers on
    #: `url` — one command instead of three terminals. It still runs as its own
    #: process, and one already running (systemd, or a previous brain) is
    #: adopted rather than started twice.
    autostart: bool = True
    #: the interpreter to start it with; "" = the brain's own, which already
    #: has faster-whisper. A separate venv is for CUDA wheels.
    python: str = ""


@dataclass(frozen=True)
class VoderConfig:
    """M3: the brain's client for ``jarvis-voder``. ``url = "off"`` degrades to
    sending ``text`` only."""

    url: str = "http://127.0.0.1:3462"
    timeout_s: float = 20.0
    sample_rate: int = 16000
    #: as `[whisper] autostart` / `python`
    autostart: bool = True
    python: str = ""


@dataclass(frozen=True)
class AddressingConfig:
    """M3 decisions 5-6: what reaches JARVIS on the remote path, and how long a
    thought is allowed to take. There is no wake word there — the addressing
    modes are the wake word."""

    default_mode: str = "byname"
    names: tuple[str, ...] = ("jarvis", "hey jarvis")
    #: Merge the fragments of one thought; 0 disables the hold window.
    #:
    #: This is paid on *every* turn, so it is the single biggest thing between
    #: the user finishing a sentence and hearing an answer. Mike's value is
    #: 2000; JARVIS uses half that, because the hold does not have to do as
    #: much work here: the edge's ``speaking{on}`` pauses the countdown, so the
    #: window only has to be long enough to *notice a continuation starting*,
    #: not to swallow one whole. What it buys, end to end, is a tolerated pause
    #: of ``hangover + transcription + hold`` — about 2 s on a GPU brain and
    #: 2.7 s on a slow CPU one. Raise it if you think out loud mid-command.
    hold_ms: int = 1000
    #: ... and never longer than this from the first words, however noisy the
    #: room (the TV, the Nest) and however many fragments follow
    max_hold_ms: int = 4000


@dataclass(frozen=True)
class EdgeConfig:
    """M3: ``python -m jarvis edge`` — the audio satellite. It owns a mic, a
    speaker and (optionally) a button, and nothing else: no models, no ONNX."""

    server_url: str = "ws://127.0.0.1:8765"
    device_id: str = "edge"
    tls_ca: str = ""
    reconnect_max_s: int = 30
    #: GPIO pin for the push-to-talk button; 0 = no button
    ptt_gpio: int = 0
    #: PortAudio input/output devices, as in [capture]/[tts]
    input_device: int | str | None = None
    output_device: int | str | None = None
    input_pipewire_node: str = ""
    output_pipewire_node: str = ""
    #: raw `[edge.segment]` overrides of Mike's measured defaults
    segment: dict = field(default_factory=dict)
    #: M11: an on-device wake word ("hey_jarvis", openWakeWord's bundled model,
    #: or a path to an .onnx). Set, nothing the mic hears is sent before it;
    #: needs requirements-edge-wake.txt. "" = no wake word (the M3 behaviour).
    wake_word: str = ""
    wake_threshold: float = 0.5
    #: follow-ups without the wake word, this long after it or after JARVIS's
    #: last answer; keep it below the brain's [capture] follow_up_s (10)
    wake_follow_s: float = 8.0
    #: a short rising chime when it wakes
    wake_earcon: bool = True

    def segmenter_options(self):
        """Build the :class:`~jarvis.audio.segment.SegmenterOptions` for this
        room. An unknown knob is an error, not a silent no-op — a typo in a
        tuning value that quietly does nothing is worse than a refused start."""
        from jarvis.audio.segment import DEFAULTS, SegmenterOptions

        known = {f.name for f in fields(SegmenterOptions)}
        unknown = sorted(set(self.segment) - known)
        if unknown:
            raise ValueError(
                f"config.toml [edge.segment]: unknown setting(s) {', '.join(unknown)}; "
                f"known: {', '.join(sorted(known))}"
            )
        return replace(DEFAULTS, **self.segment)


@dataclass(frozen=True)
class AttentionConfig:
    """M9: JARVIS speaks first. Alerts from the alarm-stack (an Alertmanager
    webhook) and stories from cybernews are said aloud when they matter and
    the owner is home (``[home]``). See PRD/milestone-9-screen-and-security-news.md."""

    enabled: bool = False
    #: the hooks listener: ``POST /alerts`` (Alertmanager) and ``GET
    #: /announce/<id>.wav`` (what the Nest Mini plays). A separate port, because
    #: the brain's own port speaks only the WebSocket handshake.
    hooks_host: str = "0.0.0.0"
    hooks_port: int = 8766
    #: how Music Assistant on the rp4 reaches that listener (jarvis-lb's NodePort)
    public_url: str = ""
    #: cybernews's LAN address; "" = no news
    news_url: str = ""
    news_interval_s: float = 120.0
    #: the longest a held item waits for a break
    max_hold_min: float = 30.0
    #: urgent (not motorcycle) interruptions spoken per hour before the rest wait
    max_interrupts_per_hour: int = 2
    #: in ``[general] timezone``; only the motorcycle alarm is spoken between them
    quiet_start: str = "23:00"
    quiet_end: str = "07:00"
    #: after the phone joins the home WiFi, wait this long before the
    #: welcome-back line, so it is said indoors rather than at the gate
    welcome_delay_s: float = 60.0
    #: one brain at a time speaks (a lease in data/attention); the dev brain
    #: (1) takes it over from the pod (0). Not a config.toml key: derived.
    lease_priority: int = 1


@dataclass(frozen=True)
class HomeConfig:
    """M9: Home Assistant — who is home (the phone on the home WiFi), when is a
    good moment, and the Nest Mini to speak on. The token is ``HA_TOKEN`` in
    ``.env``."""

    #: "" = no Home Assistant: nobody is known to be home, so nothing is spoken
    url: str = ""
    presence_entity: str = "sensor.samsung_galaxy_fold_7_wi_fi_connection"
    #: home = the SSID starts with this
    ssid_prefix: str = "Navanda"
    #: "away" only after the phone has been off the home WiFi this long
    away_grace_s: float = 120.0
    #: while this is not "off", only the motorcycle alarm is spoken
    dnd_entity: str = "sensor.samsung_galaxy_fold_7_do_not_disturb_sensor"
    #: playing -> stopped on any of these is a good moment ("the next break")
    media_players: tuple[str, ...] = ()
    #: the Music Assistant player announcements are played on; "" = the watch only
    speaker: str = ""
    #: M11 part D: a room (an edge's device id) -> the speaker in that room.
    #: An announcement in that room plays there, then the edge listens; a
    #: room not named here is spoken to on its own edge.
    room_speakers: dict[str, str] = field(default_factory=dict)
    #: the `play` skill: a device id or a room's spoken name ("bedroom") -> the
    #: Music Assistant player there. Anything else plays on ``speaker``.
    music_players: dict[str, str] = field(default_factory=dict)
    #: the `pc` skill: the switch that is the desktop PC (on = Wake-on-LAN, off =
    #: its shutdown command); "" = the switch whose name says PC or computer
    pc: str = ""
    #: the `tv` skill: what switches the TV; "" = the `remote.*` named TV, else a
    #: media player that is a TV and can be turned both on and off
    tv: str = ""
    #: its MAC address on the network it uses: switched off, the TV soon leaves
    #: the network, and only a Wake-on-LAN packet turns it on from there
    tv_mac: str = ""
    announce_volume: int = 60
    poll_s: float = 10.0


@dataclass(frozen=True)
class ClaudeCodeConfig:
    """M12: what the skill factory cannot build, a Claude Code session builds,
    started by the Claude bridge (``services/claude-bridge``) on the machine
    with Claude Code. The token is ``JARVIS_BRIDGE_TOKEN`` in ``.env``."""

    enabled: bool = False
    #: the bridge, e.g. http://192.168.0.10:8767
    url: str = ""
    #: what JARVIS calls it when he speaks of it ("Edith"); the session is
    #: told the name too
    name: str = "Claude Code"


@dataclass(frozen=True)
class Config:
    general: GeneralConfig = field(default_factory=GeneralConfig)
    persona: PersonaConfig = field(default_factory=PersonaConfig)
    wake: WakeConfig = field(default_factory=WakeConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    nlu: NLUConfig = field(default_factory=NLUConfig)
    reasoner: ReasonerConfig = field(default_factory=ReasonerConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    factory: FactoryConfig = field(default_factory=FactoryConfig)
    knowledge: KnowledgeConfig = field(default_factory=KnowledgeConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)
    # M3: the remote-edge split. Unused by the all-in-one path.
    server: ServerConfig = field(default_factory=ServerConfig)
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    voder: VoderConfig = field(default_factory=VoderConfig)
    addressing: AddressingConfig = field(default_factory=AddressingConfig)
    edge: EdgeConfig = field(default_factory=EdgeConfig)
    # M9
    attention: AttentionConfig = field(default_factory=AttentionConfig)
    home: HomeConfig = field(default_factory=HomeConfig)
    # M12
    claude_code: ClaudeCodeConfig = field(default_factory=ClaudeCodeConfig)
    #: repo-root-relative directory for models / NLU artifacts / skill scratch
    data_dir: Path = field(default_factory=lambda: _REPO_ROOT / "data")
    #: Hugging Face token (from .env / env) for authenticated model downloads
    hf_token: str | None = None
    #: M3 (.env only): the edge's own token, and the brain's `device_id:token`
    #: table. Never in config.toml, never logged.
    edge_token: str | None = None
    edge_tokens: dict[str, str] = field(default_factory=dict)
    #: Anthropic credentials (.env only; never in config.toml) — used solely
    #: by the M2 skill factory, never on the hot path
    anthropic_api_key: str | None = None
    #: M8: JARVIS_GITHUB_TOKEN — pushes its own rewrites to jarvis/self
    github_token: str | None = None
    anthropic_workspace_id: str | None = None
    #: M9 (.env only): Home Assistant's long-lived token, and the bearer token
    #: Alertmanager sends to the hooks listener. Never in config.toml, never logged.
    ha_token: str | None = field(default=None, repr=False)
    hook_token: str | None = field(default=None, repr=False)
    #: M10 (.env only): JARVIS_CONVERSE_TOKEN, what Home Assistant's `jarvis`
    #: conversation agent sends to POST /converse. Not the Alertmanager one.
    converse_token: str | None = field(default=None, repr=False)
    #: M12 (.env only): JARVIS_BRIDGE_TOKEN, the Claude bridge's bearer token
    bridge_token: str | None = field(default=None, repr=False)

    # -- derived paths -------------------------------------------------------
    @property
    def memory_dir(self) -> Path:
        """M4.5: lasting facts, one ``<device_id>.json`` each."""
        return self.data_dir / "memory"

    @property
    def interactions_dir(self) -> Path:
        """M7: the interaction log, ``<device>/<YYYY-MM-DD>.jsonl``."""
        return self.data_dir / "interactions"

    @property
    def learning_dir(self) -> Path:
        """M7: learned phrasings, the learning state, builtin failures."""
        return self.data_dir / "learning"

    @property
    def nlu_model_dir(self) -> Path:
        return self.data_dir / "models" / "nlu"

    @property
    def whisper_dir(self) -> Path:
        return self.data_dir / "models" / "whisper"

    @property
    def piper_dir(self) -> Path:
        return self.data_dir / "models" / "piper"

    @property
    def corpus_path(self) -> Path:
        return self.data_dir / "nlu" / "corpus.sqlite"

    @property
    def knowledge_db_path(self) -> Path:
        """M5: chunks, their embeddings and the vector index, in one file."""
        return self.data_dir / "knowledge" / "kb.sqlite"

    def skill_data_dir(self, name: str) -> Path:
        return self.data_dir / "skills" / name

    def skill_versions_dir(self, name: str) -> Path:
        """M2: last-3 rollback history for a learned skill (`vN.py` + meta.json)."""
        return self.data_dir / "skills" / "_versions" / name

    @property
    def remote_dir(self) -> Path:
        """M3: per-edge-device state (the addressing mode), one small file each."""
        return self.data_dir / "remote"

    @property
    def firmware_dir(self) -> Path:
        """OTA images for edges that flash themselves: ``<device_id>.bin``."""
        return self.data_dir / "firmware"

    @property
    def skill_overrides_dir(self) -> Path:
        """M8: JARVIS's own versions of builtins, loaded in place of the
        packaged ones; shared by both brains, like the learned skills."""
        return self.data_dir / "skills" / "overrides"

    @property
    def learned_skills_dir(self) -> Path:
        """Skills the factory wrote (known issue #19): under ``data/`` so the
        dev brain and the pod, which share it, share them too. The package
        ``jarvis.skills.learned`` is pointed here at discovery."""
        return self.data_dir / "skills" / "learned"

    @property
    def skill_quarantine_dir(self) -> Path:
        """M2: self-check failures and skills displaced by `revert_skill` — kept
        for inspection, never imported."""
        return self.data_dir / "skills" / "_quarantine"


def _find_config(path: str | os.PathLike[str] | None) -> Path | None:
    if path is not None:
        return Path(path).expanduser().resolve()
    cwd_candidate = Path.cwd() / _DEFAULT_CONFIG_NAME
    if cwd_candidate.is_file():
        return cwd_candidate
    root_candidate = _REPO_ROOT / _DEFAULT_CONFIG_NAME
    if root_candidate.is_file():
        return root_candidate
    return None


def _mode_or_default(value) -> str:
    """An addressing mode from the file, or the default. A typo must not leave
    the brain in a mode nothing matches."""
    from jarvis.remote.addressing import DEFAULT_MODE, is_mode  # stdlib-only

    return value if is_mode(value) else DEFAULT_MODE


def _parse_edge_tokens(raw: str | None) -> dict[str, str]:
    """``JARVIS_EDGE_TOKENS="livingroom:s3cret,kitchen:other"`` -> a dict.

    A malformed entry is skipped rather than fatal: one typo in .env should cost
    that one device its connection, not every device theirs.
    """
    out: dict[str, str] = {}
    for entry in (raw or "").split(","):
        entry = entry.strip()
        if not entry or ":" not in entry:
            continue
        device_id, _, token = entry.partition(":")
        device_id, token = device_id.strip(), token.strip()
        if device_id and token:
            out[device_id] = token
    return out


def _section(raw: dict, key: str) -> dict:
    value = raw.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"config.toml: [{key}] must be a table")
    return value


def _knowledge_config(raw: dict) -> KnowledgeConfig:
    """`[knowledge]`, with the values that would hang or break it clamped
    rather than refused: this file is also the edge's, and a brain-only typo
    should not stop a Pi from starting."""
    defaults = KnowledgeConfig()
    chunk_chars = max(100, int(raw.get("chunk_chars", defaults.chunk_chars)))
    return KnowledgeConfig(
        enabled=bool(raw.get("enabled", defaults.enabled)),
        docs_dir=str(raw.get("docs_dir", defaults.docs_dir)),
        scan_interval_s=max(1.0, float(raw.get("scan_interval_s", defaults.scan_interval_s))),
        # sqlite-vec refuses a k above 4096; far below that is already too many
        # chunks to hand a small local model
        top_k=min(max(1, int(raw.get("top_k", defaults.top_k))), 50),
        min_score=float(raw.get("min_score", defaults.min_score)),
        search_min_score=float(raw.get("search_min_score", defaults.search_min_score)),
        chunk_chars=chunk_chars,
        chunk_overlap=min(
            max(0, int(raw.get("chunk_overlap", defaults.chunk_overlap))), chunk_chars - 1
        ),
    )


def _timezone(value) -> str:
    """A zone ``zoneinfo`` knows, or "" (the machine's own). A typo should
    cost the right time, not the brain's start."""
    value = str(value or "").strip()
    if not value:
        return ""
    try:
        from zoneinfo import ZoneInfo

        ZoneInfo(value)
    except Exception:  # noqa: BLE001 — ZoneInfoNotFoundError, ValueError
        logging.getLogger(__name__).warning(
            "config.toml: [general] timezone %r is not a known zone; using the machine's", value
        )
        return ""
    return value


def _learning_config(raw: dict) -> LearningConfig:
    d = LearningConfig()
    announce = str(raw.get("announce", d.announce))
    return LearningConfig(
        enabled=bool(raw.get("enabled", d.enabled)),
        log=bool(raw.get("log", d.log)),
        keep_days=max(1, int(raw.get("keep_days", d.keep_days))),
        learn_below=float(raw.get("learn_below", d.learn_below)),
        confirm_margin=max(0.0, float(raw.get("confirm_margin", d.confirm_margin))),
        max_per_label=max(1, int(raw.get("max_per_label", d.max_per_label))),
        retrain_after=max(1, int(raw.get("retrain_after", d.retrain_after))),
        retrain_idle_s=max(0.0, float(raw.get("retrain_idle_s", d.retrain_idle_s))),
        announce=announce if announce in ("idle", "never") else d.announce,
        correction_window_s=max(0.0, float(raw.get("correction_window_s", d.correction_window_s))),
        auto_build=bool(raw.get("auto_build", d.auto_build)),
        auto_permissions=bool(raw.get("auto_permissions", d.auto_permissions)),
        max_builds_per_day=max(0, int(raw.get("max_builds_per_day", d.max_builds_per_day))),
        auto_repair=bool(raw.get("auto_repair", d.auto_repair)),
        max_repairs_per_skill_per_day=max(
            0, int(raw.get("max_repairs_per_skill_per_day", d.max_repairs_per_skill_per_day))
        ),
        probation_calls=max(0, int(raw.get("probation_calls", d.probation_calls))),
        publish_repo=str(raw.get("publish_repo", d.publish_repo)),
        publish_branch=str(raw.get("publish_branch", d.publish_branch)),
        publish_base=str(raw.get("publish_base", d.publish_base)),
    )


def _clock_time(value, default: str) -> str:
    """"HH:MM", or the default for anything that is not one."""
    text = str(value).strip()
    parts = text.split(":")
    if len(parts) == 2 and all(p.isdigit() for p in parts):
        h, m = int(parts[0]), int(parts[1])
        if 0 <= h < 24 and 0 <= m < 60:
            return f"{h:02d}:{m:02d}"
    if text != default:
        log.warning("config.toml: %r is not a time of day (HH:MM); using %s", value, default)
    return default


def _attention_config(raw: dict) -> AttentionConfig:
    d = AttentionConfig()
    return AttentionConfig(
        enabled=bool(raw.get("enabled", d.enabled)),
        hooks_host=str(raw.get("hooks_host", d.hooks_host)),
        hooks_port=int(raw.get("hooks_port", d.hooks_port)),
        public_url=str(raw.get("public_url", d.public_url)).rstrip("/"),
        news_url=str(raw.get("news_url", d.news_url)).rstrip("/"),
        news_interval_s=max(10.0, float(raw.get("news_interval_s", d.news_interval_s))),
        max_hold_min=max(1.0, float(raw.get("max_hold_min", d.max_hold_min))),
        max_interrupts_per_hour=max(0, int(raw.get("max_interrupts_per_hour", d.max_interrupts_per_hour))),
        quiet_start=_clock_time(raw.get("quiet_start", d.quiet_start), d.quiet_start),
        quiet_end=_clock_time(raw.get("quiet_end", d.quiet_end), d.quiet_end),
        welcome_delay_s=max(0.0, float(raw.get("welcome_delay_s", d.welcome_delay_s))),
        # the pod runs where Kubernetes says so; anywhere else is the dev brain
        lease_priority=0 if os.environ.get("KUBERNETES_SERVICE_HOST") else 1,
    )


def _room_speakers(value) -> dict[str, str]:
    if not isinstance(value, dict):
        log.warning("config.toml: [home] room_speakers must be a table (room = entity); ignored")
        return {}
    return {str(k): str(v) for k, v in value.items() if v}


def _home_config(raw: dict) -> HomeConfig:
    d = HomeConfig()
    return HomeConfig(
        url=str(raw.get("url", d.url)).rstrip("/"),
        presence_entity=str(raw.get("presence_entity", d.presence_entity)),
        ssid_prefix=str(raw.get("ssid_prefix", d.ssid_prefix)),
        away_grace_s=max(0.0, float(raw.get("away_grace_s", d.away_grace_s))),
        dnd_entity=str(raw.get("dnd_entity", d.dnd_entity)),
        media_players=tuple(str(m) for m in raw.get("media_players", d.media_players)),
        speaker=str(raw.get("speaker", d.speaker)),
        room_speakers=_room_speakers(raw.get("room_speakers", {})),
        music_players=_room_speakers(raw.get("music_players", {})),
        pc=str(raw.get("pc", d.pc)),
        tv=str(raw.get("tv", d.tv)),
        tv_mac=str(raw.get("tv_mac", d.tv_mac)).strip(),
        announce_volume=min(100, max(1, int(raw.get("announce_volume", d.announce_volume)))),
        poll_s=max(1.0, float(raw.get("poll_s", d.poll_s))),
    )


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Build a :class:`Config`. Missing file -> all defaults. Env overrides win."""
    if os.environ.get("JARVIS_SANDBOX") != "1":
        # secrets visible to os.getenv elsewhere — but never inside the factory's
        # sandbox, where untrusted code runs (`factory.sandbox.sandbox_env`)
        load_dotenv()

    raw: dict = {}
    config_path = _find_config(path)
    if config_path is not None:
        with config_path.open("rb") as fh:
            raw = tomllib.load(fh)

    general = _section(raw, "general")
    persona = _section(raw, "persona")
    wake = _section(raw, "wake")
    capture = _section(raw, "capture")
    stt = _section(raw, "stt")
    tts = _section(raw, "tts")
    nlu = _section(raw, "nlu")
    reasoner = _section(raw, "reasoner")
    memory = _section(raw, "memory")
    factory = _section(raw, "factory")
    knowledge = _section(raw, "knowledge")
    learning = _section(raw, "learning")
    paths = _section(raw, "paths")
    # M3
    server = _section(raw, "server")
    whisper = _section(raw, "whisper")
    voder = _section(raw, "voder")
    addressing = _section(raw, "addressing")
    edge = _section(raw, "edge")
    # M9
    attention = _section(raw, "attention")
    home = _section(raw, "home")
    claude_code = _section(raw, "claude_code")

    # Environment overrides (kept from the 2024 code).
    language = os.getenv("language") or general.get("language", "en")
    active_persona = os.getenv("JARVIS_PERSONA") or persona.get("active", "jarvis")
    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    # ANTHROPIC_API_KEY is the SDK's own
    # env var; `api_key` is what older .env files used.
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("api_key")
    anthropic_workspace_id = os.getenv("ANTHROPIC_WORKSPACE_ID")
    edge_token = os.getenv("JARVIS_EDGE_TOKEN")
    edge_tokens = _parse_edge_tokens(os.getenv("JARVIS_EDGE_TOKENS"))

    data_dir_raw = paths.get("data_dir", "data")
    data_dir = Path(data_dir_raw)
    if not data_dir.is_absolute():
        data_dir = (_REPO_ROOT / data_dir).resolve()

    return Config(
        general=GeneralConfig(language=language, timezone=_timezone(general.get("timezone", ""))),
        persona=PersonaConfig(
            active=active_persona,
            ack_after_s=max(0.0, float(persona.get("ack_after_s", 0.4))),
            ack_timeout_s=max(0.0, float(persona.get("ack_timeout_s", 1.5))),
            still_every_s=max(0.0, float(persona.get("still_every_s", 3.0))),
        ),
        wake=WakeConfig(
            model=wake.get("model", "hey_jarvis"),
            threshold=float(wake.get("threshold", 0.5)),
        ),
        capture=CaptureConfig(
            sample_rate=int(capture.get("sample_rate", 16000)),
            frame_ms=int(capture.get("frame_ms", 80)),
            window_timeout_s=float(capture.get("window_timeout_s", 8.0)),
            silence_s=float(capture.get("silence_s", 1.0)),
            follow_up_s=float(capture.get("follow_up_s", 10.0)),
            barge_in=bool(capture.get("barge_in", False)),
            barge_in_min_speech_s=float(capture.get("barge_in_min_speech_s", 0.6)),
            barge_in_threshold=float(capture.get("barge_in_threshold", 0.0)),
            allow_interrupt=bool(capture.get("allow_interrupt", True)),
            vad_threshold=float(capture.get("vad_threshold", 0.0)),
            device=capture.get("device") if capture.get("device") != "" else None,
            pipewire_node=str(capture.get("pipewire_node", "")),
        ),
        stt=STTConfig(
            model=stt.get("model", "medium.en"),
            compute_type=stt.get("compute_type", "int8"),
            device=stt.get("device", "cpu"),
            language=stt.get("language", language),
        ),
        tts=TTSConfig(
            voice=tts.get("voice", "en_GB-alan-medium"),
            pipewire_node=str(tts.get("pipewire_node", "")),
        ),
        nlu=NLUConfig(
            embedding_model=nlu.get(
                "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            threshold=float(nlu.get("threshold", 0.35)),
            similarity_floor=float(nlu.get("similarity_floor", 0.30)),
            meta_action_threshold=float(nlu.get("meta_action_threshold", 0.6)),
            compound=bool(nlu.get("compound", True)),
        ),
        reasoner=ReasonerConfig(
            enabled=bool(reasoner.get("enabled", True)),
            base_url=reasoner.get("base_url", "http://localhost:11434"),
            model=reasoner.get("model", "qwen2.5:3b"),
            correct_misheard=bool(reasoner.get("correct_misheard", True)),
            guess_timeout_s=float(reasoner.get("guess_timeout_s", 8.0)),
            answer_questions=bool(reasoner.get("answer_questions", True)),
            plan_commands=bool(reasoner.get("plan_commands", True)),
            reason_timeout_s=float(reasoner.get("reason_timeout_s", 15.0)),
            answer_within_s=max(2.0, float(reasoner.get("answer_within_s", 10.0))),
            think=bool(reasoner.get("think", False)),
        ),
        memory=MemoryConfig(
            turns=int(memory.get("turns", 8)),
            idle_forget_s=float(memory.get("idle_forget_s", 900.0)),
            max_facts=int(memory.get("max_facts", 200)),
        ),
        factory=FactoryConfig(
            model=os.getenv("ANTHROPIC_MODEL") or factory.get("model", "claude-opus-5"),
            sandbox_timeout_s=float(factory.get("sandbox_timeout_s", 10.0)),
            sandbox_mem_mb=int(factory.get("sandbox_mem_mb", 512)),
            sandbox_cpu_s=int(factory.get("sandbox_cpu_s", 5)),
            max_generate_attempts=int(factory.get("max_generate_attempts", 5)),
        ),
        knowledge=_knowledge_config(knowledge),
        learning=_learning_config(learning),
        server=ServerConfig(
            host=str(server.get("host", "0.0.0.0")),
            port=int(server.get("port", 8765)),
            tls_cert=str(server.get("tls_cert", "")),
            tls_key=str(server.get("tls_key", "")),
            allow_insecure=bool(server.get("allow_insecure", False)),
            max_size=int(server.get("max_size", 4 * 1024 * 1024)),
            ping_interval_s=float(server.get("ping_interval_s", 20.0)),
            hello_timeout_s=float(server.get("hello_timeout_s", 10.0)),
            trusted_proxy_header=str(server.get("trusted_proxy_header", "")),
            trusted_proxy_peers=tuple(
                str(p) for p in server.get("trusted_proxy_peers", [])
            ),
        ),
        whisper=WhisperConfig(
            url=str(whisper.get("url", "http://127.0.0.1:3461")),
            timeout_s=float(whisper.get("timeout_s", 20.0)),
            autostart=bool(whisper.get("autostart", True)),
            python=str(whisper.get("python", "")),
        ),
        voder=VoderConfig(
            url=str(voder.get("url", "http://127.0.0.1:3462")),
            timeout_s=float(voder.get("timeout_s", 20.0)),
            sample_rate=int(voder.get("sample_rate", 16000)),
            autostart=bool(voder.get("autostart", True)),
            python=str(voder.get("python", "")),
        ),
        addressing=AddressingConfig(
            default_mode=_mode_or_default(addressing.get("default_mode")),
            names=tuple(str(n) for n in addressing.get("names", ["jarvis", "hey jarvis"])),
            hold_ms=int(addressing.get("hold_ms", 1000)),
            max_hold_ms=max(0, int(addressing.get("max_hold_ms", 4000))),
        ),
        edge=EdgeConfig(
            server_url=str(edge.get("server_url", "ws://127.0.0.1:8765")),
            device_id=str(edge.get("device_id", "edge")),
            tls_ca=str(edge.get("tls_ca", "")),
            reconnect_max_s=int(edge.get("reconnect_max_s", 30)),
            ptt_gpio=int(edge.get("ptt_gpio", 0)),
            input_device=edge.get("input_device") if edge.get("input_device") != "" else None,
            output_device=edge.get("output_device") if edge.get("output_device") != "" else None,
            input_pipewire_node=str(edge.get("input_pipewire_node", "")),
            output_pipewire_node=str(edge.get("output_pipewire_node", "")),
            segment=dict(_section(edge, "segment")),
            wake_word=str(edge.get("wake_word", "")).strip(),
            wake_threshold=min(0.99, max(0.05, float(edge.get("wake_threshold", 0.5)))),
            wake_follow_s=max(2.0, float(edge.get("wake_follow_s", 8.0))),
            wake_earcon=bool(edge.get("wake_earcon", True)),
        ),
        attention=_attention_config(attention),
        home=_home_config(home),
        claude_code=ClaudeCodeConfig(
            enabled=bool(claude_code.get("enabled", False)),
            url=str(claude_code.get("url", "")).rstrip("/"),
            name=str(claude_code.get("name", "")).strip() or "Claude Code",
        ),
        data_dir=data_dir,
        hf_token=hf_token,
        ha_token=os.getenv("HA_TOKEN") or None,
        hook_token=os.getenv("JARVIS_HOOK_TOKEN") or None,
        converse_token=os.getenv("JARVIS_CONVERSE_TOKEN") or None,
        bridge_token=os.getenv("JARVIS_BRIDGE_TOKEN") or None,
        anthropic_api_key=anthropic_api_key,
        github_token=os.getenv("JARVIS_GITHUB_TOKEN") or None,
        anthropic_workspace_id=anthropic_workspace_id,
        edge_token=edge_token,
        edge_tokens=edge_tokens,
    )

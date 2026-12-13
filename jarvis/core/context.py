"""``Context`` — the only thing a skill's ``run()`` is handed.

Keeps skills decoupled from the audio/core stack. M1 exposes ``say`` (speak a
line immediately, e.g. progress chatter), ``data_dir`` (per-skill scratch
directory, created on request), ``config``, and an optional ``llm`` (the Ollama
reasoner, or ``None``). ``schedule``/``http`` land with the M2 sandbox.

``edges`` is what a skill may ask of the connected edge devices
(``jarvis.remote.server.EdgeControl``) — only under ``python -m jarvis serve``;
``None`` everywhere else.

``memory`` (M4.5) is what the device this turn came from has been asked to
remember (``jarvis.core.memory.DeviceMemory``): ``remember(text)``,
``facts()``. ``None`` when the registry was built without one.

``attention`` (M9) is the attention loop (``jarvis.attention.Attention``):
``news_digest()``, ``alert_digest()``, ``quiet(minutes)``, ``resume()``.
``None`` unless ``python -m jarvis serve`` runs with ``[attention] enabled``.

``knowledge`` is the local knowledge base (M5, ``jarvis.knowledge.Knowledge``),
or ``None`` when ``[knowledge] enabled = false``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from datetime import datetime

    from jarvis.attention import Attention
    from jarvis.config import Config
    from jarvis.core.memory import DeviceMemory
    from jarvis.core.reasoner import Reasoner
    from jarvis.knowledge import Knowledge
    from jarvis.remote.server import EdgeControl


@dataclass
class Context:
    say: Callable[[str], None]
    config: "Config"
    _data_dir: Path
    llm: "Reasoner | None" = None
    edges: "EdgeControl | None" = None
    memory: "DeviceMemory | None" = None
    knowledge: "Knowledge | None" = None
    attention: "Attention | None" = None
    #: what "now" is before the time zone is applied (tests pin it)
    clock: "Callable[[], datetime] | None" = None

    def now(self) -> "datetime":
        """The current time where the speaker is (``[general] timezone``), not
        the server's. Skills use this, never ``datetime.now()``."""
        from jarvis.core.clock import local

        return local(self.config, self.clock() if self.clock else None)

    @property
    def data_dir(self) -> Path:
        """Per-skill scratch directory, created lazily on first access."""
        self._data_dir.mkdir(parents=True, exist_ok=True)
        return self._data_dir

"""Optional local LLM client (Ollama HTTP), capability-probed at startup.

Used to style-rewrite dynamic lines into the active persona's voice and, for a
transcript the NLU gave up on, to guess what was misheard (M4,
``jarvis/core/mishear.py``) and then to plan or answer it (M4.5,
``jarvis/core/reasoning.py``). It is never on the hot path for understanding or
dispatch, and JARVIS is fully functional without it — ``available`` is
``False`` and callers fall back to plain phrasing / canned lines.
"""

from __future__ import annotations

import logging

import time

import requests

log = logging.getLogger(__name__)


#: of a turn's ``answer_within_s``, what is kept back to say the answer
SPEAK_RESERVE_S = 1.0
#: less than this left, and a call is not worth starting
MIN_CALL_S = 0.5


class Reasoner:
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "qwen2.5:3b",
        timeout: float = 30.0,
        think: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        #: sent as Ollama's ``think``: a qwen3-class model otherwise reasons
        #: at length before every reply (12.5 s against 0.25 s for one guess)
        self.think = think
        self.available = False
        #: ``time.monotonic()`` by which the turn in progress must be
        #: answering (the orchestrator sets it; ``None`` between turns). Every
        #: call gets only what is left: the mishearing guess, reasoning, the
        #: persona's rewrite, a skill's ``ctx.llm``.
        self.deadline: float | None = None

    def _timeout(self, wanted: float) -> float:
        deadline = self.deadline
        if deadline is None:
            return wanted
        left = deadline - time.monotonic()
        if left < MIN_CALL_S:
            raise TimeoutError("no time left in this turn")
        return min(wanted, left)

    @classmethod
    def from_config(cls, config) -> "Reasoner":
        r = cls(
            base_url=config.reasoner.base_url,
            model=config.reasoner.model,
            think=config.reasoner.think,
        )
        if config.reasoner.enabled:
            r.probe()
        else:
            log.info("reasoner disabled in config")
        return r

    def probe(self) -> bool:
        """Check a reachable Ollama with the configured model. Never raises."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3)
            resp.raise_for_status()
            names = {m.get("name", "") for m in resp.json().get("models", [])}
            # match "qwen2.5:3b" against "qwen2.5:3b" or a bare "qwen2.5"
            self.available = any(
                n == self.model or n.split(":")[0] == self.model.split(":")[0]
                for n in names
            )
        except Exception as exc:  # noqa: BLE001 - degradation is the point
            log.info("reasoner unavailable (%s): %s", self.base_url, exc)
            self.available = False
        log.info(
            "reasoner tier: %s", "ollama:" + self.model if self.available else "none"
        )
        return self.available

    def generate(
        self,
        system: str,
        prompt: str,
        *,
        temperature: float = 0.7,
        timeout: float | None = None,
        format: str | None = None,
    ) -> str:
        """``format="json"`` holds the model to a JSON reply (Ollama's own
        constraint, not a request in the prompt)."""
        body = {
            "model": self.model,
            "system": system,
            "prompt": prompt,
            "stream": False,
            "think": self.think,
            "options": {"temperature": temperature},
        }
        if format is not None:
            body["format"] = format
        resp = requests.post(
            f"{self.base_url}/api/generate",
            json=body,
            timeout=self._timeout(self.timeout if timeout is None else timeout),
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()

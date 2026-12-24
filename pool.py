"""Free Gemini models with pacing, and fallback when one runs out for the day."""

import asyncio
import logging
import os
import time

import requests
from forecasting_tools import GeneralLlm

logger = logging.getLogger(__name__)

STRONG = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]
LIGHT = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
SECONDS_BETWEEN_CALLS = {**{m: 13 for m in STRONG}, **{m: 5 for m in LIGHT}}

_locks: dict[str, asyncio.Lock] = {}
_last_call: dict[str, float] = {}
_failures: dict[str, int] = {}
calls: dict[str, int] = {}
seconds: dict[str, float] = {}


def available_models() -> set[str]:
    """Ask Google which models this key can see."""
    response = requests.get(
        "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000",
        headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
        timeout=30,
    )
    response.raise_for_status()
    return {m["name"].removeprefix("models/") for m in response.json()["models"]}


class FreePool(GeneralLlm):
    """Each call starts on the next model in the list and falls through on failure."""

    def __init__(self, models: list[str], **kwargs) -> None:
        super().__init__(model=f"gemini/{models[0]}", **kwargs)
        self.names = models
        self._turn = 0
        self._members = {
            m: GeneralLlm(model=f"gemini/{m}", allowed_tries=1, timeout=240, **kwargs)
            for m in models
        }

    async def invoke(self, prompt, system_prompt=None) -> str:
        start = self._turn
        self._turn += 1
        n = len(self.names)
        order = [self.names[(start + i) % n] for i in range(n)]
        last_error: Exception | None = None
        for name in order:
            if _failures.get(name, 0) >= 2:
                continue
            try:
                async with _locks.setdefault(name, asyncio.Lock()):
                    gap = SECONDS_BETWEEN_CALLS.get(name, 13)
                    wait = _last_call.get(name, -1e9) + gap - time.monotonic()
                    if wait > 0:
                        await asyncio.sleep(wait)
                    _last_call[name] = time.monotonic()
                began = time.monotonic()
                answer = await self._members[name].invoke(prompt, system_prompt)
                seconds[name] = seconds.get(name, 0) + time.monotonic() - began
                calls[name] = calls.get(name, 0) + 1
                _failures[name] = 0
                return answer
            except Exception as error:
                last_error = error
                _failures[name] = _failures.get(name, 0) + 1
                reason = " ".join(str(error).split())[:160]
                print(f"{name} failed: {type(error).__name__}: {reason}", flush=True)
        raise RuntimeError("No free model could answer") from last_error

"""Forecasting bot that runs on free models and free search.

Built on Metaculus's MIT-licensed template (main.py). Usage:
  python bot.py            forecast on the season tournament and MiniBench
  python bot.py --test     forecast on Metaculus's bot testing area
"""

import argparse
import asyncio
import logging
import os
import sys
import time

from forecasting_tools import ApiFilter, MetaculusClient, MetaculusQuestion

import pool
from main import SpringTemplateBot2027
from research import research

# The library's own "current tournament" constant still points at Fall 2026.
TOURNAMENTS = [33232, "minibench"]
FORECASTS_PER_QUESTION = 3
MAX_QUESTIONS_PER_RUN = 12


class FreeForecastBot(SpringTemplateBot2027):
    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            return await research(question, self.get_llm("parser", "llm"))


def make_bot(publish: bool) -> FreeForecastBot:
    seen = pool.available_models()
    light = [m for m in pool.LIGHT if m in seen]
    strong = [m for m in pool.STRONG if m in seen]
    if not light or not strong:
        sys.exit("Google no longer lists the free models this bot uses.")
    # The light models stand in only when every strong one is used up.
    forecaster = pool.FreePool(strong)
    backup = pool.FreePool(light)
    parser = pool.FreePool(light, temperature=0)
    strong_invoke = forecaster.invoke

    async def invoke_with_backup(prompt, system_prompt=None):
        try:
            return await strong_invoke(prompt, system_prompt)
        except RuntimeError:
            return await backup.invoke(prompt, system_prompt)

    forecaster.invoke = invoke_with_backup
    return FreeForecastBot(
        research_reports_per_question=1,
        predictions_per_research_report=FORECASTS_PER_QUESTION,
        publish_reports_to_metaculus=publish,
        skip_previously_forecasted_questions=True,
        enable_summarize_research=False,
        required_successful_predictions=0.3,
        llms={
            "default": forecaster,
            "summarizer": parser,
            "parser": parser,
            "researcher": "no_research",
        },
    )


async def run(test: bool) -> int:
    client = MetaculusClient()
    bot = None
    failed = made = 0
    for tournament in ["bot-testing-area"] if test else TOURNAMENTS:
        try:
            questions = await client.get_questions_matching_filter(
                ApiFilter(
                    allowed_tournaments=[tournament],
                    allowed_statuses=["open"],
                    group_question_mode="unpack_subquestions",
                )
            )
        except Exception as error:
            print(f"::warning::Could not load {tournament}: {type(error).__name__}")
            failed += 1
            continue
        if not test:
            questions = [q for q in questions if not q.already_forecasted]
        # Soonest to close first, so a busy day never costs us an expiring question.
        questions.sort(key=lambda q: q.close_time.timestamp() if q.close_time else 9e12)
        questions = questions[: 4 if test else MAX_QUESTIONS_PER_RUN - made]
        print(f"{tournament}: {len(questions)} to forecast")
        if not questions:
            continue
        bot = bot or make_bot(publish=True)
        bot.skip_previously_forecasted_questions = not test
        for question in questions:
            began = time.monotonic()
            try:
                await bot.forecast_question(question)
                made += 1
                print(f"One forecast posted in {time.monotonic() - began:.0f}s", flush=True)
            except Exception as error:
                failed += 1
                print(f"::warning::One question failed: {type(error).__name__}")
    average = {m: round(pool.seconds[m] / n) for m, n in pool.calls.items()}
    print(f"Done. Forecasts posted: {made}. Failed: {failed}. Calls: {pool.calls}")
    print(f"Average seconds per call: {average}")
    return made


if __name__ == "__main__":
    # Run logs are public, so forecasts and reasoning stay out of them.
    logging.basicConfig(level=logging.CRITICAL)
    logging.disable(logging.ERROR)
    args = argparse.ArgumentParser()
    args.add_argument("--test", action="store_true")
    for key in ("METACULUS_TOKEN", "GEMINI_API_KEY"):
        if not os.getenv(key):
            sys.exit(f"{key} is not set yet.")
    asyncio.run(run(args.parse_args().test))

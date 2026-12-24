# Free forecasting bot

An AI bot for the [Metaculus FutureEval](https://www.metaculus.com/futureeval/participate/) forecasting contest. It uses free Gemini models, free Keenable search and GitHub Actions.

For each question it searches the web, reads the sources the question names, asks up to three models for a forecast, and submits the middle answer. It runs without a person changing or approving forecasts.

- `bot.py` runs everything
- `pool.py` paces the free models and switches when one runs out
- `research.py` searches and reads pages
- `main.py` holds the prompts and is Metaculus's own MIT-licensed [template](https://github.com/Metaculus/metac-bot-template)

It needs two repository secrets: `METACULUS_TOKEN` and `GEMINI_API_KEY`.

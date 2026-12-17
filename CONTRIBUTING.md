# Contributing

Thanks for helping. The project has no third-party dependencies, so setup is just Python 3.12 or newer.

## Run it
```bash
python app.py                      # http://127.0.0.1:8001
python cli.py "calm morning walk"  # or from the terminal
```

## Before a pull request
```bash
python -m unittest discover -s tests -t . -v
python data_quality.py             # if you touched train_data.csv
python evaluate.py                 # if you touched the model; mention the accuracy change
```
CI runs the tests on Python 3.12 and 3.13.

## Guidelines
- Journal text is private: never log it, store it or send it anywhere.
- Adding a route means editing `app.py`, `api/index.py`, `vercel.json` and `openapi.json`; a test fails if they drift apart.
- Keep the standard-library-only rule. If you think a dependency is needed, open an issue first.
- Be honest about accuracy. Report cross-validated numbers, not training accuracy.
- Add a test for every new behaviour.

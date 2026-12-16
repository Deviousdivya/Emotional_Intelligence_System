# Architecture

```
 train_data.csv ──► EmotionModel ──► HybridNaiveBayes (state)      ─┐
                       │           └► HybridNaiveBayes (intensity) ─┼─► analyze() ─► _recommendation()
 journal text + context ─► _prepare_input (validate, clamp) ────────┘
```

## Modules
| File | Role |
| :--- | :--- |
| `emotion_model.py` | Tokenizer, `HybridNaiveBayes` (word counts, categorical counts, Gaussian numbers), `EmotionModel` (`analyze`, `explain`, `analyze_many`, `trends`) and the rule-based recommendation. |
| `catalog.py` | Plain-language text for every state, step and timing. |
| `trends.py` | Summarises a run of results (stateless). |
| `app.py` | Local stdlib HTTP server: static files, the API, rate limiting, CORS, ETags. |
| `api/index.py` | The same API as a Vercel function. |
| `http_utils.py`, `ratelimit.py` | Shared helpers: request ids, CORS, env parsing, ETags, sliding-window limiter. |
| `model_io.py` | Pickle-free JSON save and load of a trained model. |
| `evaluate.py`, `tune.py`, `data_quality.py`, `bench.py`, `cli.py` | Tools around the model. |

## Request flow
1. The handler checks the body size, parses JSON and requires an object.
2. `_prepare_input` rejects empty or over-long text and clamps sleep, energy, stress and duration.
3. Two models score the entry: emotional state and intensity. An optional temperature softens over-confident probabilities.
4. `_recommendation` turns state, intensity, energy and time of day into a suggested step and timing.
5. The response is returned with `Cache-Control: no-store`. Nothing is written or logged.

## Scaling notes
- Training takes about 0.1 s for 1,200 rows, so a cold serverless start retrains. For a much larger set, train once with `model_io.py` and load the JSON.
- The local server is single-process with threads; put it behind a reverse proxy for real traffic, and prefer the Vercel function or the Docker image.
- The rate limiter is in memory and per process. Use the proxy's limiter when running several processes.
- Adding a route means editing `app.py`, `api/index.py`, `vercel.json` and `openapi.json`; a test fails if they drift apart.

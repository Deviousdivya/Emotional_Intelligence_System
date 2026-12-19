# FAQ

**Is my journal text stored?** No. It is analysed in memory and returned. Nothing is written to disk or logged.

**How accurate is it?** About 60% for emotional state (chance is about 17%) and about 25% for intensity (chance is 20%). Treat intensity as a rough hint. Run `python evaluate.py` for the current numbers.

**Is this a diagnosis?** No. It is a small statistical model and not a substitute for professional help. If you or someone else is in danger, contact local emergency services.

**Why does it say it is uncertain?** When the top state has under 60% probability the response has `uncertain_flag: true`. A temperature above 1 (`STATE_TEMPERATURE`) makes stated confidence more honest.

**Can I use it from another website?** Set `ALLOWED_ORIGINS` to the origins you trust; cross-origin access is off by default.

**Can I add my own data?** Add rows to `train_data.csv`, run `python data_quality.py`, then `python evaluate.py` to see the effect.

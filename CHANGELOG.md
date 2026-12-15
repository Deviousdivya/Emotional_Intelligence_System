# Changelog

## Unreleased
### Added
- Unit and HTTP tests, GitHub Actions on Python 3.12 and 3.13.
- `/api/health`, `/api/explain`, `/api/batch`, `/api/trends`, `/api/catalog`.
- `evaluate.py` (cross-validation, Brier score, confusion matrix), `cli.py`, `model_io.py`.
- Per-client rate limiting, request ids, opt-in CORS, Dockerfile, OpenAPI description.

### Notes
- Measured accuracy: about 60% for emotional state (chance about 17%), about 25% for intensity (chance 20%).

## 1.0.0
- Initial release: hybrid Naive Bayes model, local web app and Vercel function.

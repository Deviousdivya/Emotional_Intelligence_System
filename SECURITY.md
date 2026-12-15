# Security and privacy

## What the app does with a journal entry
The text and context are analysed in memory and returned. They are not written to disk, not logged and not sent to any third party. Server logs record no request bodies.

## Limits that protect the service
- Request body: 128 KB. Journal text: 5,000 characters. Batch: 25 check-ins. Trends: 60.
- The local server limits POSTs per client (default 60 a minute, `RATE_LIMIT`).
- CORS is off unless `ALLOWED_ORIGINS` lists an origin.
- Model files are JSON, never pickle, so loading one cannot run code.

## Reporting a problem
Please open a private security advisory on GitHub rather than a public issue. Do not include real journal entries.

## Not a medical device
The model is a small statistical classifier. It is not a diagnosis and not a substitute for professional help. If you or someone else is in danger, contact local emergency services.

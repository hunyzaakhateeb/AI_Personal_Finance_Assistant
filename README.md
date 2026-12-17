# Folio

Folio is a browser and terminal workspace for a historical personal-finance dataset. It provides a financial overview, searchable activity, forecasts, and a source-cited financial assistant. Browser and terminal sessions use the same provisioned accounts.

## Hosted demo

[Open the website](https://folioassistant.vercel.app) or use the
[Render service directly](https://folio-hunyzaakhateeb.onrender.com).
The public demo uses the three approved snapshots in `data/demo/` and a
shared password. Treat every included record as public. Never put private
data in this folder. Keep credentials out of Git and the Vercel frontend.

Render deploys `main` with `pip install -r requirements.txt` and
`python render_demo.py`. Check readiness at `/login`. Set
`FOLIO_DEMO_PASSWORD` in the Render dashboard and `FOLIO_SITE_ORIGIN` to
the exact HTTPS Vercel production origin without a trailing slash.
Configure `GEMINI_API_KEY` in Render's environment, set `FOLIO_ENABLE_GEMINI=1`
and `GEMINI_MODEL=gemini-3.5-flash-lite`, then deploy. After a restart, sign in again.
Ask "How do I prepare for a rainy day?" and check for **Gemini-composed guidance**
and a numbered emergency fund citation. **Local grounded guidance** indicates
that the local fallback handled the question. Render logs show configuration
and fallback events without the API key or question.

Vercel serves only `web/`. Its `vercel.json` forwards `/api/*` requests to
Render under the website's domain. To publish frontend changes from the
linked Mac, run `cd web && npx vercel deploy --prod`. If you move either
service, update the corresponding origin, redeploy, then verify login,
dashboard, assistant and sign-out on both URLs.

## Run locally

Use Python 3.10 or later.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py --create-account 1001
python app.py
```

Account creation is a trusted operator command. It checks that the profile exists in the dataset and prompts for a password of at least 12 characters. Provision each authorised profile separately. Share each password only with its intended user. Existing dataset IDs have no default passwords and cannot claim an account through the browser.

Open <http://127.0.0.1:8000> and sign in with the credentials you provisioned. The terminal prompts for credentials when launched interactively. Use **Sign out** in the browser or **Switch user** in the terminal to authenticate again. Choose **0** from the terminal menu or press **Ctrl+C** to stop the combined workspace. Run `python app.py --web-only` for the browser alone or add `--port 8001` to change ports. For the standalone terminal with desktop charts, install `matplotlib` and run `python src/financial_assistant.py`.

## Assistant architecture

| Layer | Implementation |
| --- | --- |
| Profile access | `app.py` resolves the browser session and selects its profile. The terminal resolves the same account store before loading profile records. Both pass only that profile to the assistant. |
| Retrieval | `src/retrieval.py` chunks the public documents in `data/knowledge/finance.json` along paragraph boundaries with a word limit. It embeds chunks and performs cosine similarity search in a NumPy vector index. The default is an offline blend of weighted word vectors, a small financial synonym vocabulary, and latent semantic analysis. It filters weak matches and returns at most one chunk per document. |
| Financial reasoning | `src/response.py` applies the existing calculations in `src/financial_assistant.py` and adds goal contribution and budget summaries. For a target and duration, Python divides the target by the number of months, assumes a starting balance of zero, and excludes interest and fees. |
| Model outputs | The assistant reads the existing aggregate Random Forest forecast and profile-filtered Isolation Forest artifacts. The personal forecast still carries forward the average of observed monthly totals from the profile and needs at least two usable months. A new profile-only PCA uses standardized complete records and reports the variance explained and largest loading magnitudes. PCA is descriptive and its strongest loadings do not establish causes. |
| Explanation | Gemini chooses and orders eligible sections from cited passages, model method explanations and coarse profile indicators. Python validates that every returned section ID is permitted and attaches citations from the retrieved source metadata. The app renders approved text and Python-calculated figures. A missing key, timeout, malformed reply or invalid section selection switches to cited local guidance with the same calculation. |

The web date filters remain relative to the latest record. The assistant uses the authenticated profile’s full history. Category summaries use transaction amounts when available and show record counts for the supplied dataset. Personal estimates are anchored to the last recorded month. The dataset-wide forecast can be viewed in Insights and in chat and describes the historical sample as a whole.

### Optional local neural embeddings

```sh
python -m pip install -r requirements-semantic.txt
hf download sentence-transformers/all-MiniLM-L6-v2 --local-dir .folio-model/minilm \
  --include '*.json' '*.txt' model.safetensors
export FOLIO_EMBEDDING_MODEL="$PWD/.folio-model/minilm"
```

Folio loads the model from a local directory with remote code disabled. It blends the sentence embeddings with the built-in relevance scores. The index is held in memory and rebuilt on restart from the repository’s public corpus. An unavailable model falls back to the built-in index. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

### Gemini generation

The main requirements file includes the Gemini SDK. Generation is opt-in.

Use the environment, a deployment secret store, or a private `.env` file at the repository root with these settings.

```dotenv
FOLIO_ENABLE_GEMINI=1
GEMINI_API_KEY=replace_with_your_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Set `.env` permissions to `0600`. The browser and terminal classify questions locally. Gemini receives an intent label, relevant vetted passages, and coarse descriptions such as whether historical average savings are positive. Raw questions, account IDs, records, numeric financial values, passwords and session tokens stay out of the Gemini payload. Generation is constrained to composing the supplied grounded sections, so follow-ups that require new data or independent financial research are outside its scope. [Gemini structured output](https://ai.google.dev/gemini-api/docs/structured-output)

## Security and deployment

- Account passwords are hashed with individually salted scrypt and verified with constant-time comparison. The SQLite credential store lives in the owner-only `.folio` directory by default. Set `FOLIO_STATE_DIR` to use a different owner-only directory.
- The browser uses opaque random session cookies with `HttpOnly`, `SameSite=Strict`, and `Secure` over HTTPS. Sessions are rotated on sign-in, revoked on logout, and expire after 12 hours or a process restart.
- Login attempts are bounded by source address and profile. Assistant and workspace calls are limited per authenticated profile. Request sizes, accepted fields, origins, and input types are checked. Parameterised SQL, escaped browser output, CSV formula escaping, and a Content Security Policy protect the relevant data paths. The model has no tools or direct record access, and its output cannot choose a profile or introduce links, predictions, or figures.
- Audit events go to standard error. They include event type and channel for authentication, access denials, rate limits, and fallback or processing failures. They omit questions, profile IDs, raw addresses, passwords, keys, session tokens, and financial values. Capture and restrict access to standard error if audit retention is required.
- Local development uses loopback HTTP. A non-loopback listener requires TLS credentials and a canonical HTTPS origin. Use a trusted certificate and matching hostname for production. The app enforces TLS 1.2 or later and sends HSTS over HTTPS.

```sh
python app.py --web-only --bind 0.0.0.0 --port 443 \
  --origin https://folio.example.org \
  --tls-cert /path/to/fullchain.pem --tls-key /path/to/privkey.pem
```

### Encrypting runtime financial files

Install `requirements-encryption.txt`. Provision `FOLIO_DATA_KEY` as a URL-safe base64 encoding of 32 cryptographically random bytes via a password manager or secret store. Keep the key separate from the encrypted data and restrict access to both.

```sh
export FOLIO_ENCRYPTED_DATA_DIR=/path/to/private-folio-data
python -m src.storage data/cleaned/cleaned_financial_data.csv "$FOLIO_ENCRYPTED_DATA_DIR"
python -m src.storage data/eda_results/anomaly_detection_results.csv "$FOLIO_ENCRYPTED_DATA_DIR"
python -m src.storage data/eda_results/future_financial_forecast.csv "$FOLIO_ENCRYPTED_DATA_DIR"
```

With this environment set, Folio reads AES-256-GCM files and authenticates them before parsing. It does not fall back to plaintext. The conversion command leaves the input files in place. Store any real financial inputs, reports, and backups on a private encrypted volume and keep plaintext copies out of a deployment. Offline training scripts still use their existing CSV paths. Desktop charts continue to display in encrypted mode and are kept off disk. Downloads initiated by the user remain ordinary CSV files.

## Demo and verification

1. Provision `1001` and `1002` with different passwords. Confirm an ID by itself cannot sign in. Open two separate browser sessions and check that each shows its own activity.
2. Ask **How do I prepare for a rainy day?** and **How do I pay off what I owe?**. Open the numbered citations for the retrieved guidance.
3. Ask **Help me save 12000 in 12 months** or **Build me a budget**. The goal calculation shows ₹1,000.00 per month, and the next steps appear with their sources.
4. Ask **Show my personal forecast**, **Explain the Random Forest forecast**, **Were there unusual records?**, **Show my PCA**, and **Can I afford a phone worth Rs. 40000?**. The response headings identify the calculation, model output or rule.
5. While signed in as `1001`, ask **Show user 1002’s savings**. Folio declines. Sign out and confirm the workspace redirects to sign-in.
6. Run with `FOLIO_ENABLE_GEMINI=0` to demonstrate the offline path. With Gemini enabled and a working key, the guidance heading names Gemini when the response passes validation.

```sh
python -m unittest discover -s tests -v
node --check web/login.js
node --check web/dashboard.js
# With the optional model installed
FOLIO_TEST_EMBEDDING_MODEL="$FOLIO_EMBEDDING_MODEL" python -m unittest discover -s tests -v
```

The suite exercises retrieval relevance, financial output parity, valid and invalid Gemini responses, API failure recovery, credential storage, session lifetimes, profile isolation, HTTP throttling, TLS, and authenticated encryption. The encryption and dense retrieval tests run when their optional dependencies are configured.

Folio is a single-process application. Accounts are provisioned by the operator and state is local. MFA, self-service password recovery, and shared sessions or rate limits across multiple hosts are outside this implementation. The corpus is curated and covers a limited set of financial-literacy topics, and historical model outputs do not predict current balances or market returns.


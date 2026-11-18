# Field Copilot: Gemini setup

The copilot calls Gemini on Vertex AI as a service account, `field-copilot`. Nobody downloads a
key for it. Each person logs in with their own Google account and is allowed to *act as* the
service account (impersonation). The login token stays in that person's own gcloud profile
(`%APPDATA%\gcloud` on Windows), never in the repo.

```
your Google login  --(Token Creator)-->  field-copilot  --(Vertex AI User)-->  Gemini
```

Never commit a key file or `.env`. Both are in `.gitignore`, and `tests/test_no_secrets.py`
fails if a private key is ever tracked.

All commands below are single lines, so they work the same in PowerShell and Git Bash.
Replace `PROJECT_ID` with the project ID and `NAME@andrew.cmu.edu` with a teammate's account.

## 1. Project owner, once

```
gcloud auth login
gcloud config set project PROJECT_ID
gcloud services enable aiplatform.googleapis.com
gcloud iam service-accounts create field-copilot --display-name="Field Copilot"
gcloud projects add-iam-policy-binding PROJECT_ID --member="serviceAccount:field-copilot@PROJECT_ID.iam.gserviceaccount.com" --role="roles/aiplatform.user"
```

Then, for **each person who will run the copilot, including yourself**:

```
gcloud iam service-accounts add-iam-policy-binding field-copilot@PROJECT_ID.iam.gserviceaccount.com --member="user:NAME@andrew.cmu.edu" --role="roles/iam.serviceAccountTokenCreator"
```

This grants one permission on the service account only. It gives no access to the project,
its billing, or the owner's Google account. To remove someone, run the same command with
`remove-iam-policy-binding`. Every grant is listed under Console > IAM & Admin > Service Accounts >
field-copilot > Permissions.

Recommended: set a budget alert under Billing > Budgets & alerts, since all calls are billed to
this project.

## 2. Each person, once

1. Install the gcloud CLI: `winget install Google.CloudSDK` (Windows), then open a new terminal.
2. Log in as the service account (a browser opens; use your own account):
   ```
   gcloud auth application-default login --impersonate-service-account=field-copilot@PROJECT_ID.iam.gserviceaccount.com
   ```
   If it complains that you are not logged in, run `gcloud auth login` first and repeat.
3. Copy `copilot/.env.example` to `.env` in the repo root and fill in `GOOGLE_CLOUD_PROJECT`
   and `COPILOT_SERVICE_ACCOUNT`.
4. Build the data once, if `processed/` and `results/` are empty (they are not in Git):
   ```
   uv run --locked python load_field.py
   uv run --locked python model.py --sources petrobras_field
   uv run --locked python field_scores.py
   ```
5. Check the setup:
   ```
   uv run --locked --with google-genai==3.4.0 python -m copilot check-auth
   ```
   It should end with `Gemini login works.` If not, the message says what to fix.

## Common problems

| Message | Fix |
|---|---|
| `No Google login found` | Step 2.2 |
| `Google refused the request (permission)` | The owner has not run the Token Creator command for your account yet (step 1), or your login expired: repeat step 2.2 |
| `Model ... was not found` | Check `GOOGLE_CLOUD_LOCATION` (use `global`) and that step 1 enabled the Vertex AI API |
| `GOOGLE_CLOUD_PROJECT is not set` | Step 2.3 |
| `google-genai is not installed` | Add `--with google-genai==3.4.0` to the `uv run` command |

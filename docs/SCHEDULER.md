# Reliable paper-trade scheduler

GitHub-hosted cron is only a backup for `paper-trade`: it can lag or skip
runs. The reliable trigger is a free cron-job.org HTTP ping of type
`paper-tick` into GitHub's `repository_dispatch` API. Both trigger kinds run
the same workflow jobs; the bot chooses pre-open, in-session, or post-close
behavior from the current time and dedupes on the target trading session.

## 1. Create the GitHub token

Create a **fine-grained personal access token**; do not use a classic token
and do not put the token anywhere in this repository.

1. GitHub avatar → **Settings** → **Developer settings** →
   **Fine-grained tokens** → **Generate new token**.
2. Name it `quant-research-paper-tick` and choose an expiration you can
   rotate (for example 90 days).
3. Under **Repository access**, choose **Only select repositories** and select
   exactly `Riyu-D1/quant-research`.
4. Under **Repository permissions**, set **Contents** to **Read and write**
   (`contents:write`). Leave every other permission at no access. GitHub's
   mandatory metadata read permission is fine.
5. Generate the token and copy it once. It is stored only in cron-job.org in
   the next step. Never commit it, paste it into an issue/PR, or write it in
   this file.

## 2. Create the cron-job.org jobs

cron-job.org is free and does not limit the number of jobs under fair use.
Create **one job per row below** (nine total). Do not combine rows: the
scheduler's hour/minute selectors are Cartesian, so one job cannot represent
these exact pairs without adding unintended times.

For every job:

1. Open <https://cron-job.org/> → sign in → **Cronjobs** → **Create cronjob**.
2. Set **Title** to the row's title.
3. Set **URL** to:
   `https://api.github.com/repos/Riyu-D1/quant-research/dispatches`
4. In **Schedule**, choose user-defined/custom scheduling, timezone **UTC**,
   every month, every day of month, weekdays **Monday–Friday**, and the row's
   single hour/minute.
5. Open **Advanced**:
   - **Request method**: `POST`
   - **Custom headers**:
     - `Accept: application/vnd.github+json`
     - `Authorization: Bearer <paste the fine-grained PAT here>`
     - `Content-Type: application/json`
     - `X-GitHub-Api-Version: 2022-11-28`
   - **Request body**:
     ```json
     {"event_type":"paper-tick"}
     ```
6. Enable failure notifications if cron-job.org offers them. Enabling
   response saving is useful for the first day; successful dispatch calls
   return `204 No Content`.
7. Save/create the job.

| Title | UTC time | Weekdays |
|---|---:|---|
| `quant-paper-tick-0810` | 08:10 | Mon–Fri |
| `quant-paper-tick-1500` | 15:00 | Mon–Fri |
| `quant-paper-tick-1520` | 15:20 | Mon–Fri |
| `quant-paper-tick-1610` | 16:10 | Mon–Fri |
| `quant-paper-tick-1730` | 17:30 | Mon–Fri |
| `quant-paper-tick-1905` | 19:05 | Mon–Fri |
| `quant-paper-tick-2200` | 22:00 | Mon–Fri |
| `quant-paper-tick-2220` | 22:20 | Mon–Fri |
| `quant-paper-tick-2330` | 23:30 | Mon–Fri |

cron-job.org does not support a custom `User-Agent` header; its own outgoing
user agent is sufficient for the GitHub API.

## 3. Verify without placing extra orders

Run one job manually from cron-job.org if the interface offers a test/run-now
button, or wait for its first scheduled execution. Then check:

1. cron-job.org execution history shows HTTP `204`.
2. GitHub → `Riyu-D1/quant-research` → **Actions** → **paper-trade** shows a
   `repository_dispatch` run.
3. If the matching GitHub cron also fires, one run may wait because of the
   workflow concurrency group. The second run is expected to be a clean no-op
   when the first already served that target session.

## Rotation and incident response

- Rotate the PAT before expiration by repeating step 1 and replacing only the
  `Authorization` header value in all nine cron-job.org jobs.
- If the token may have leaked, revoke it immediately in GitHub's fine-grained
  token list, then create and install a replacement.
- Do not commit the token or store it in this repository. The only secret in
  this setup is the PAT inside cron-job.org's `Authorization` header.

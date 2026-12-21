# Deployment guide

Enough for another engineer to redeploy AgriVibe on a single AWS EC2 server. Plain HTTP, one instance, no load balancer.

## What you need

- An AWS account, an OpenAI key that can use the chat model you choose (the Moderations endpoint is optional), a
  Pinecone key, Copernicus Data Space OAuth credentials, and optionally a Langfuse project.
- The fork: https://github.com/Thisumi1/agrivibes

## 1. Launch the server

| Setting | Value |
| --- | --- |
| Region | ap-south-1 (Mumbai) |
| Image | Ubuntu Server 24.04 LTS |
| Type | m7i-flex.large (2 vCPU, 8 GB). Smaller types ran out of memory while building the images. |
| Disk | 30 GiB gp3 |
| Key pair | A new .pem key, kept only on the maintainer's laptop and never committed |

Security group (inbound only):

| Type | Port | Source |
| --- | --- | --- |
| SSH | 22 | The maintainer's **IPv4** address as `/32`. Get it with `curl -4 https://checkip.amazonaws.com`. The "My IP" button picked an IPv6 address for me, which did not work. |
| Custom TCP | 7860 | 0.0.0.0/0 |

Allocate an **Elastic IP** and associate it with the instance, so the URL survives stops and starts.

## 2. Install Docker and get the code

```bash
ssh -i agrivibe-key.pem ubuntu@<elastic-ip>
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker ubuntu     # log out and back in afterwards
git clone https://github.com/Thisumi1/agrivibes.git
cd agrivibes
```

Do not copy `compose.override.yaml` to the server: it publishes the backend port.

## 3. Secrets

Create `~/agrivibes/.env` from the laptop, so keys never pass through chat or Git:

```bash
scp -i agrivibe-key.pem /path/to/agrivibes/.env ubuntu@<elastic-ip>:~/agrivibes/.env
ssh -i agrivibe-key.pem ubuntu@<elastic-ip> "chmod 600 ~/agrivibes/.env"
```

Make sure it contains the keys from `.env.example`, plus:

```
LANGFUSE_PUBLIC_KEY=...
LANGFUSE_SECRET_KEY=...
LANGFUSE_BASE_URL=...            # must match your Langfuse region
LANGFUSE_ENVIRONMENT=production
MODERATION=true
FRONTEND_PORT=7860
CHAT_MODEL=openai:gpt-6-luna     # a model your key can use
JUDGE_MODEL=openai:gpt-6-luna
```

To add a line later, use `printf '\nNAME=value\n' >> .env`. A plain `echo` glued my new line onto the last one
(`FRONTEND_PORT=7860CHAT_MODEL=...`) because the file had no trailing newline.

## 4. Start

```bash
docker compose up -d --build
docker compose ps        # wait until all three services say (healthy)
```

Open `http://<elastic-ip>:7860`. All services use `restart: unless-stopped`. The frontend waits 180 seconds for the
backend (`AGRIVIBE_TIMEOUT`), and there is no proxy in front that could cut a slow answer short.

## 5. Load documents

Upload the three PDFs in `backend/samples/` through `POST /documents` (category `cultivation_guide`, `policy` or
`farm_record`). The backend is not published, so call it from inside the network, for example with a short-lived
container:

```bash
docker run --rm --network agrivibes_default -v ~/agrivibes/backend/samples:/f curlimages/curl \
  -s -F "file=@/f/paddy_cultivation_guide.pdf;type=application/pdf" -F "category=cultivation_guide" \
  http://backend:8000/documents
```

Never leave the PDFs in `backend/corpus_attack/` in this index.

## 6. Check it

- Ask `Should I spray?` in the browser. You should get "Which field is this about?".
- Langfuse, environment `production`: one `clarify` trace and one `chat` trace per message.
- From another machine, ports 8000 and 8001 must time out.
- `docker compose logs backend | grep -i "moderation failed"` should be empty.

## Operating

| Task | Command |
| --- | --- |
| Logs | `docker compose logs -f backend` |
| Update | `git pull && docker compose up -d --build` |
| Restart the backend | `docker compose restart backend` (forgets saved fields and pending questions) |
| Stop for the night | Stop the EC2 instance in the console. The Elastic IP keeps the URL. |

## Cost control and teardown

- AWS budget alerts are set, and the account runs on credits.
- The OpenAI key is the organisation's. A spending limit must be set by its owner.
- **Teardown after the viva:** terminate the instance, release the Elastic IP, delete the volume if it was kept, delete
  the key pair and the security group, and remove the budget. Delete or rotate the keys that were on the server.

## Problems I hit

| Symptom | Cause and fix |
| --- | --- |
| Chat answers 500, log shows `model_not_found` (403) | The key cannot use the default model. Set `CHAT_MODEL` and `JUDGE_MODEL` in `.env`, then `docker compose up -d --force-recreate backend`. |
| `invalid IP address: 7860CHAT_MODEL=...` | Two `.env` lines joined. Fix the file as described in step 3. |
| SSH times out | My home IP changed. Update the SSH rule. |
| SSH drops after a few minutes idle | Connect with `ssh -o ServerAliveInterval=30 ...`. The app keeps running. |
| FieldSat unhealthy | `COPERNICUS_*` empty in `.env`. |
# Deploy Resume Tailor to AWS

The single-host stack runs Caddy, Next.js, FastAPI and PostgreSQL with pgvector on your existing EC2 instance. Docker keeps the database, uploads and generated PDFs on the host disk. Host or Availability Zone downtime takes the app offline.

## Prepare the existing host

Connect over your existing SSH or [Session Manager](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager.html) setup and confirm Docker Engine and Compose are available. Check that the instance has enough free disk for container images and application data. Verify that the host's data volume is encrypted and covered by a snapshot policy. [Amazon EBS encryption](https://docs.aws.amazon.com/ebs/latest/userguide/ebs-encryption.html)

```bash
sudo docker compose version
df -h
sudo ss -ltnp
```

If this host already runs a reverse proxy on ports 80 or 443, integrate with that proxy before starting Compose. On a dedicated host, allow inbound TCP ports 80 and 443 in its EC2 security group and point the app hostname at the instance's stable public address. Set up the Clerk production instance for that domain and apply its DNS records. Use the production publishable key, secret key and Frontend API origin in the deployment environment. [Clerk production deployment](https://clerk.com/docs/guides/development/deployment/production)

If you can't add DNS records for the domain (a DuckDNS name, for example), set `CLERK_ISSUER` to `https://<your site>/__clerk`. The site then serves Clerk through its own address, and no other setting is needed. Changing `CLERK_ISSUER` requires rebuilding the web image.

## Release the app

The existing server runs from `/home/ubuntu/resume-tailor`; to update it, go to [Update the existing server](#update-the-existing-server). For a new host, put a reviewed source revision at `/opt/resume-tailor`. These commands assume the host can fetch the repository. For a private repository, transfer the same source revision through your existing authenticated artifact channel.

```bash
sudo git clone https://github.com/krunalbaraskar/resume-tailor.git /opt/resume-tailor
cd /opt/resume-tailor
sudo git checkout --detach COMMIT_SHA
sudo install -m 0600 deploy/.env.prod.example deploy/.env.prod
sudoedit deploy/.env.prod
```

Set `SITE_ADDRESS` to the public hostname and `CLERK_AUTHORIZED_PARTIES` to its full `https://` origin. Set `POSTGRES_PASSWORD` using `openssl rand -hex 32` and store it with the deployment credentials. Set a working cloud model key and model ID. The API receives the Clerk secret at runtime. The web image builds with the publishable key, so changing that key requires a rebuild.

```bash
sudo docker compose -f deploy/docker-compose.prod.yml --env-file deploy/.env.prod \
  up -d --build --wait --wait-timeout 300
```

From your workstation, check the HTTPS site and API readiness. Then sign in with a designated production test account, upload a disposable resume, submit a question and generate a PDF. This exercises Clerk, file storage, the model provider, streaming and the LaTeX compiler. The first ingestion can take longer while the embedding model downloads.

```bash
curl --fail --show-error https://resume.example.com/
curl --fail --show-error https://resume.example.com/api/ready
```

## Update the existing server

Compose records the folder a running site was started from. Release from that folder, because it holds the real `.env.prod`:

```bash
sudo docker inspect resumepilot-prod-db-1 | grep compose.project.working_dir
```

Back up the database, then check out the reviewed commit. Build one image at a time while the old containers keep serving, and switch over at the end. Run `df -h /` before each build: the API image needs about 4 GB free while it builds, the web image about 2 GB.

```bash
cd /home/ubuntu/resume-tailor
git fetch origin && git status -sb && git log --oneline origin/main..HEAD   # stop if the server has changes GitHub lacks
sudo sh -c "umask 077; docker exec resumepilot-prod-db-1 pg_dump -Fc -U resumepilot resumepilot > /var/backups/resume-tailor.dump"
git checkout --detach COMMIT_SHA
dc() { sudo docker compose -f deploy/docker-compose.prod.yml --env-file deploy/.env.prod "$@"; }
dc build api
dc build web
dc up -d --no-build --wait --wait-timeout 300
```

If space is short, `sudo docker builder prune -f` clears build cache only.

## Operate and recover

- Check `docker compose ps` and `docker compose logs --tail 100` on the host with the same Compose file and env file. Docker rotates service logs locally. Use the HTTPS readiness URL for uptime checks.
- Deploy app revisions as described in [Update the existing server](#update-the-existing-server). The API applies Alembic migrations on startup. Record the running revision and take a pre-release EBS snapshot before deploying schema changes. Roll back code to the previous revision only when the current schema supports it.
- Include the Docker data volume and deployment environment file in your backup plan. Restrict snapshot access and retain the deployment credentials independently. For recovery, restore the disk to a replacement host, bring up the Compose project, and check that existing accounts, files and generated outputs are readable before pointing production traffic at it.

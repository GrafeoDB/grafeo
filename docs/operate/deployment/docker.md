# Docker

The simplest way to run grafeo-server. All cloud deployment guides build on these images.

## Quick Start

```bash
# Temporary database, removed with the container
docker run --rm -p 7474:7474 -e GRAFEO_AUTH_TOKEN=my-secret-token grafeo/grafeo-server

# Persistent storage in the volume grafeo-data
docker run -p 7474:7474 -e GRAFEO_AUTH_TOKEN=my-secret-token -v grafeo-data:/data grafeo/grafeo-server
```

The images listen on `0.0.0.0`, so they refuse to start without credentials: set `GRAFEO_AUTH_TOKEN` (or `GRAFEO_AUTH_USER` and `GRAFEO_AUTH_PASSWORD`), or `GRAFEO_ALLOW_UNAUTHENTICATED=true` on a trusted network. The database lives in `/data`. Keep that volume on a local or attached disk, not on a network file share, and run one container per database.

Studio UI available at `http://localhost:7474/studio/`.

## Docker Compose

```yaml
services:
  grafeo:
    image: grafeo/grafeo-server:latest
    ports:
      - "7474:7474"
    volumes:
      - grafeo-data:/data
    environment:
      - GRAFEO_AUTH_TOKEN=${GRAFEO_AUTH_TOKEN}
      - GRAFEO_SESSION_TTL=300
      - GRAFEO_LOG_FORMAT=json
    restart: unless-stopped

volumes:
  grafeo-data:
```

```bash
docker compose up -d
```

## Production Example

```bash
docker run -p 7474:7474 \
  -e GRAFEO_AUTH_TOKEN=$API_TOKEN \
  -v grafeo-data:/data \
  -v /etc/grafeo/certs:/certs:ro \
  grafeo/grafeo-server:full \
  --host 0.0.0.0 \
  --data-dir /data \
  --tls-cert /certs/cert.pem \
  --tls-key /certs/key.pem \
  --rate-limit 1000 \
  --cors-origins "https://app.example.com" \
  --log-format json
```

Arguments after the image name replace the image's defaults, so the command names `--host 0.0.0.0` and `--data-dir /data` itself.

## Health Check

All HTTP tiers expose a health endpoint:

```bash
curl http://localhost:7474/health
```

```json
{
  "status": "ok",
  "features": {
    "languages": ["gql", "cypher", "sparql", "gremlin", "graphql", "sql-pgq"],
    "engine": ["parallel", "wal", "spill", "mmap"],
    "server": ["gwp"]
  }
}
```

## Building from Source

```bash
# Standard tier
docker build --target standard -t grafeo-server:standard .

# Full tier
docker build --target full -t grafeo-server:full .

# GWP tier (~7 MB)
docker build --target gwp -t grafeo-server:gwp .

# Bolt tier (~8 MB)
docker build --target bolt -t grafeo-server:bolt .
```

For full tier comparison, environment variables, and API docs, see [grafeo-server](../../project/ecosystem/grafeo-server.md).

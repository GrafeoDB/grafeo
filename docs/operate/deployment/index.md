# Deployment

Grafeo-server can be deployed anywhere Docker runs. These guides cover a server, a cloud VM and Kubernetes.

A database lives in one directory, opened by one grafeo-server process. Keep it on a local or attached block disk (a cloud VM's data disk, or a `ReadWriteOnce` Kubernetes volume), run one instance, and stop the old one before the new one starts when you update. Network file shares are not supported for the database, and object storage is for backups only. Serverless platforms without a disk (Container Apps, App Runner, Cloud Run) suit a temporary database only: its data is lost whenever the instance stops.

## Deployment Options

| Option | Database on | Temporary database on |
|--------|-------------|-----------------------|
| [Docker](docker.md) | a Docker volume on the host's disk | a container without a volume |
| [Azure](azure.md) | a VM with a managed disk, or AKS | Container Apps |
| [AWS](aws.md) | an EC2 instance with an EBS volume, or EKS | App Runner |
| [Google Cloud](gcp.md) | a Compute Engine VM with a persistent disk, or GKE | Cloud Run |
| [Kubernetes](kubernetes.md) | a `ReadWriteOnce` volume on AKS, EKS, GKE or self-managed | |

## Choosing a Tier

All deployment guides use the same Docker images. Pick the tier that matches your workload:

| Tier | Tag | Transport | Use Case |
|------|-----|-----------|----------|
| **gwp** | `grafeo-server:gwp` | gRPC :7688 | Sidecar, CI/CD, edge |
| **bolt** | `grafeo-server:bolt` | Bolt :7687 | Neo4j driver compatibility |
| **standard** | `grafeo-server:latest` | HTTP :7474 | General purpose, Studio UI |
| **full** | `grafeo-server:full` | All protocols | Production with auth, TLS, AI/search |

See [grafeo-server](../../project/ecosystem/grafeo-server.md) for detailed tier comparison, environment variables, and API reference.

## Common Configuration

All deployments support the same environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `GRAFEO_DATA_DIR` | `/data` in the images | Database directory |
| `GRAFEO_QUERY_TIMEOUT` | `30` | Query timeout in seconds |
| `GRAFEO_SESSION_TTL` | `300` | Transaction session timeout in seconds |
| `GRAFEO_LOG_FORMAT` | `pretty` | `pretty` or `json` (use `json` for cloud logging) |
| `GRAFEO_AUTH_TOKEN` | _(none)_ | Bearer token; the images refuse to start without credentials |
| `GRAFEO_ALLOW_UNAUTHENTICATED` | `false` | Start without credentials, on a trusted network only |

Full configuration reference: [Configuration](../../get-started/configuration.md)

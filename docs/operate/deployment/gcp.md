# Google Cloud

Run grafeo-server on Google Cloud: on a Compute Engine VM with a persistent disk, on GKE, or on Cloud Run for a temporary database.

## Storage

- **Database file**: on a block disk, a Persistent Disk or Hyperdisk. One grafeo-server process opens a database, so run one instance, and stop the old one before the new one starts when you update.
- **Not supported for the database file**: network file shares, such as Filestore, and Cloud Storage volume mounts.
- **Cloud Storage**: for backups only, never for a live database. Copy backups made with [`grafeo backup`](../../get-started/cli.md#backup-restore) there.

## Option 1: a Compute Engine VM with a persistent disk

### 1. Create the VM with a data disk

```bash
gcloud compute instances create grafeo-vm \
  --zone europe-west4-a \
  --machine-type e2-small \
  --image-family ubuntu-2204-lts \
  --image-project ubuntu-os-cloud \
  --create-disk name=grafeo-data,size=32GB,type=pd-balanced,auto-delete=no \
  --tags grafeo

gcloud compute firewall-rules create allow-grafeo \
  --allow tcp:7474 \
  --target-tags grafeo
```

`auto-delete=no` keeps the disk, and the database on it, when the VM is deleted.

### 2. Format and mount the disk

On the VM, format the disk and mount it at `/datadrive`, with an `/etc/fstab` line so it is mounted after a reboot: follow [Format and mount a non-boot disk on a Linux VM](https://cloud.google.com/compute/docs/disks/format-mount-disk-linux).

### 3. Run grafeo-server

Install Docker on the VM ([Docker Engine on Ubuntu](https://docs.docker.com/engine/install/ubuntu/)), then:

```bash
sudo mkdir -p /datadrive/grafeo

sudo docker run -d --name grafeo --restart unless-stopped --stop-signal SIGINT --stop-timeout 60 \
  -p 7474:7474 \
  -v /datadrive/grafeo:/data \
  -e GRAFEO_AUTH_TOKEN=$GRAFEO_AUTH_TOKEN \
  -e GRAFEO_LOG_FORMAT=json \
  grafeo/grafeo-server:full
```

The server is at `http://<vm-external-ip>:7474/`. For HTTPS, pass `--tls-cert` and `--tls-key` (see [Docker](docker.md#production-example)) or put a load balancer in front.

### Updating

```bash
sudo docker pull grafeo/grafeo-server:full
sudo docker stop grafeo && sudo docker rm grafeo
# then the docker run command from step 3
```

The database is unavailable from the stop until the new container has opened it. `--stop-signal SIGINT` makes `docker stop` ask the server to close the database, and `--stop-timeout 60` gives it up to a minute to do so.

## Option 2: GKE

Run the [Kubernetes](kubernetes.md) manifests on GKE. Its default storage class, `standard-rwo`, gives a `ReadWriteOnce` volume on a Persistent Disk, which is what the database file needs. Do not use a Filestore storage class for it.

```bash
gcloud container clusters create grafeo-cluster --zone europe-west4-a --num-nodes 1
gcloud container clusters get-credentials grafeo-cluster --zone europe-west4-a
```

## Option 3: Cloud Run, for a temporary database

Cloud Run scales to zero, but it has no block disk to mount. The server writes its database to the instance's in-memory file system, which counts against the instance's memory, and **the data is lost whenever the instance stops**: on scale to zero, on a restart and on every deployment. Use it to try Grafeo, or for data you load again at each start. Never mount a Cloud Storage bucket or a Filestore share for the database.

```bash
printf %s "$GRAFEO_AUTH_TOKEN" | gcloud secrets create grafeo-auth-token --data-file=-

gcloud run deploy grafeo-server \
  --image docker.io/grafeo/grafeo-server:full \
  --port 7474 \
  --region europe-west4 \
  --min-instances 0 \
  --max-instances 1 \
  --cpu 1 \
  --memory 2Gi \
  --set-secrets "GRAFEO_AUTH_TOKEN=grafeo-auth-token:latest" \
  --set-env-vars "GRAFEO_LOG_FORMAT=json" \
  --allow-unauthenticated

gcloud run services describe grafeo-server \
  --region europe-west4 \
  --format 'value(status.url)'
```

The service's account needs the Secret Manager Secret Accessor role (`roles/secretmanager.secretAccessor`) on the secret. `--max-instances 1` keeps one database: a second instance would start with its own, empty one. `--allow-unauthenticated` lets requests reach the server, which still asks for the token. For a private service, deploy with `--no-allow-unauthenticated` and grant `roles/run.invoker` to the users and service accounts that may call it.

## Cost

Prices depend on region and size: see the [Google Cloud pricing calculator](https://cloud.google.com/products/calculator).

## Monitoring

```bash
# Cloud Run logs
gcloud run services logs tail grafeo-server --region europe-west4

# On the VM
sudo docker logs grafeo
```

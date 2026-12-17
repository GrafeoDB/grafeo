# Azure

Run grafeo-server on Azure: on a virtual machine with a managed disk, on AKS, or on Container Apps for a temporary database.

## Storage

- **Database file**: on a block disk, an Azure managed disk. One grafeo-server process opens a database, so run one instance, and stop the old one before the new one starts when you update.
- **Not supported for the database file**: network file shares, such as Azure Files.
- **Blob Storage**: for backups only, never for a live database. Copy backups made with [`grafeo backup`](../../get-started/cli.md#backup-restore) there.

## Option 1: a virtual machine with a managed disk

### 1. Create the VM with a data disk

```bash
az group create --name grafeo-rg --location westeurope

az vm create \
  --resource-group grafeo-rg \
  --name grafeo-vm \
  --image Ubuntu2204 \
  --size Standard_B2s \
  --admin-username azureuser \
  --generate-ssh-keys \
  --data-disk-sizes-gb 32

az vm open-port --resource-group grafeo-rg --name grafeo-vm --port 7474
```

### 2. Format and mount the disk

On the VM, format the data disk and mount it at `/datadrive`, with an `/etc/fstab` line so it is mounted after a reboot: follow [Format and mount Azure managed data disks on Linux VMs](https://learn.microsoft.com/azure/virtual-machines/linux/disks-format-mount-data-disks-linux).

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

The server is at `http://<vm-public-ip>:7474/`. For HTTPS, pass `--tls-cert` and `--tls-key` (see [Docker](docker.md#production-example)) or put a reverse proxy in front.

### Updating

```bash
sudo docker pull grafeo/grafeo-server:full
sudo docker stop grafeo && sudo docker rm grafeo
# then the docker run command from step 3
```

The database is unavailable from the stop until the new container has opened it. `--stop-signal SIGINT` makes `docker stop` ask the server to close the database, and `--stop-timeout 60` gives it up to a minute to do so.

## Option 2: AKS

Run the [Kubernetes](kubernetes.md) manifests on AKS. Its default storage class, `managed-csi`, gives a `ReadWriteOnce` volume on an Azure managed disk, which is what the database file needs. Do not use the `azurefile-csi` or `azureblob-*` storage classes for it.

```bash
az aks create --resource-group grafeo-rg --name grafeo-cluster --node-count 1 --generate-ssh-keys
az aks get-credentials --resource-group grafeo-rg --name grafeo-cluster
```

## Option 3: Container Apps, for a temporary database

Container Apps scales to zero and costs nothing while idle, but it has no block disk to mount. Without one, the server writes its database to the replica's own temporary storage, and **the data is lost whenever the replica stops**: on scale to zero, on a restart and on every update. Use it to try Grafeo, or for data you load again at each start. Never mount an Azure Files share for the database.

```bash
az containerapp env create \
  --name grafeo-env \
  --resource-group grafeo-rg \
  --location westeurope

az containerapp create \
  --name grafeo-server \
  --resource-group grafeo-rg \
  --environment grafeo-env \
  --image grafeo/grafeo-server:full \
  --target-port 7474 \
  --ingress external \
  --min-replicas 0 \
  --max-replicas 1 \
  --cpu 1.0 \
  --memory 2.0Gi \
  --secrets auth-token=$GRAFEO_AUTH_TOKEN \
  --env-vars GRAFEO_AUTH_TOKEN=secretref:auth-token GRAFEO_LOG_FORMAT=json

az containerapp show \
  --name grafeo-server \
  --resource-group grafeo-rg \
  --query properties.configuration.ingress.fqdn \
  -o tsv
```

`--max-replicas 1` keeps one database: a second replica would start with its own, empty one. The server is at `https://<fqdn>/`.

## Cost

Prices depend on region and size: see the [Azure pricing calculator](https://azure.microsoft.com/pricing/calculator/).

## Monitoring

```bash
# Container Apps logs
az containerapp logs show --name grafeo-server --resource-group grafeo-rg

# On the VM
sudo docker logs grafeo
```

# AWS

Run grafeo-server on AWS: on an EC2 instance with an EBS volume, on EKS, or on App Runner for a temporary database.

## Storage

- **Database file**: on a block disk, an EBS volume. One grafeo-server process opens a database, so run one instance, and stop the old one before the new one starts when you update.
- **Not supported for the database file**: network file shares, such as EFS.
- **S3**: for backups only, never for a live database. Copy backups made with [`grafeo backup`](../../get-started/cli.md#backup-restore) there.

## Option 1: an EC2 instance with an EBS volume

### 1. Launch the instance with a data volume

```bash
aws ec2 run-instances \
  --image-id $UBUNTU_AMI_ID \
  --instance-type t3.small \
  --key-name $KEY_NAME \
  --security-group-ids $SG_ID \
  --subnet-id $SUBNET_ID \
  --block-device-mappings '[{"DeviceName":"/dev/sdf","Ebs":{"VolumeSize":32,"VolumeType":"gp3","DeleteOnTermination":false}}]' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=grafeo}]'
```

`DeleteOnTermination: false` keeps the volume, and the database on it, when the instance is terminated. The security group must allow inbound TCP on port 7474.

### 2. Format and mount the volume

On the instance, format the volume and mount it at `/datadrive`, with an `/etc/fstab` line so it is mounted after a reboot: follow [Make an Amazon EBS volume available for use](https://docs.aws.amazon.com/ebs/latest/userguide/ebs-using-volumes.html). On Nitro instances the volume appears as an NVMe device, not as `/dev/sdf`.

### 3. Run grafeo-server

Install Docker on the instance ([Docker Engine on Ubuntu](https://docs.docker.com/engine/install/ubuntu/)), then:

```bash
sudo mkdir -p /datadrive/grafeo

sudo docker run -d --name grafeo --restart unless-stopped --stop-signal SIGINT --stop-timeout 60 \
  -p 7474:7474 \
  -v /datadrive/grafeo:/data \
  -e GRAFEO_AUTH_TOKEN=$GRAFEO_AUTH_TOKEN \
  -e GRAFEO_LOG_FORMAT=json \
  grafeo/grafeo-server:full
```

The server is at `http://<instance-public-ip>:7474/`. For HTTPS, pass `--tls-cert` and `--tls-key` (see [Docker](docker.md#production-example)) or put a load balancer in front.

### Updating

```bash
sudo docker pull grafeo/grafeo-server:full
sudo docker stop grafeo && sudo docker rm grafeo
# then the docker run command from step 3
```

The database is unavailable from the stop until the new container has opened it. `--stop-signal SIGINT` makes `docker stop` ask the server to close the database, and `--stop-timeout 60` gives it up to a minute to do so.

## Option 2: EKS

Run the [Kubernetes](kubernetes.md) manifests on EKS, with the Amazon EBS CSI driver installed and a storage class that uses it (`ebs.csi.aws.com`), so the claim gets a `ReadWriteOnce` EBS volume. A new EKS cluster may have no default storage class: mark that class as the default, or name it in the claim's `storageClassName`. Do not use an EFS storage class for it.

```bash
eksctl create cluster --name grafeo-cluster --region eu-west-1 --nodes 1
```

## Option 3: App Runner, for a temporary database

App Runner keeps an instance ready while the service is idle, but it has no volume to mount. The server writes its database to the instance's own temporary storage, and **the data is lost whenever the instance is replaced**: on a deployment, a restart, or when the service is paused. Use it to try Grafeo, or for data you load again at each start.

App Runner pulls images from Amazon ECR, so copy the image to a repository of your own first:

```bash
aws ecr create-repository --repository-name grafeo-server
aws ecr get-login-password | docker login --username AWS --password-stdin $ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com
docker pull grafeo/grafeo-server:full
docker tag grafeo/grafeo-server:full $ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/grafeo-server:full
docker push $ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/grafeo-server:full
```

Then create a scaling configuration with one instance at most, since a second instance would hold a second database with its own data, and the service:

```bash
aws apprunner create-auto-scaling-configuration \
  --auto-scaling-configuration-name grafeo-one \
  --max-size 1

aws apprunner create-service \
  --service-name grafeo-server \
  --source-configuration '{
    "ImageRepository": {
      "ImageIdentifier": "'$ACCOUNT_ID'.dkr.ecr.'$REGION'.amazonaws.com/grafeo-server:full",
      "ImageRepositoryType": "ECR",
      "ImageConfiguration": {
        "Port": "7474",
        "RuntimeEnvironmentVariables": {
          "GRAFEO_LOG_FORMAT": "json",
          "GRAFEO_AUTH_TOKEN": "'$GRAFEO_AUTH_TOKEN'"
        }
      }
    },
    "AuthenticationConfiguration": {"AccessRoleArn": "'$ECR_ACCESS_ROLE_ARN'"},
    "AutoDeploymentsEnabled": false
  }' \
  --instance-configuration '{"Cpu": "1 vCPU", "Memory": "2 GB"}' \
  --health-check-configuration '{"Protocol": "HTTP", "Path": "/health"}' \
  --auto-scaling-configuration-arn $GRAFEO_ONE_ARN
```

`$ECR_ACCESS_ROLE_ARN` is a role that lets App Runner read the repository, and `$GRAFEO_ONE_ARN` the ARN that `create-auto-scaling-configuration` returned. The server is at the service URL that `aws apprunner describe-service` reports.

## Cost

Prices depend on region and size: see the [AWS Pricing Calculator](https://calculator.aws/).

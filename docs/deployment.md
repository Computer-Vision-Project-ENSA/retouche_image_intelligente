# Deployment guide (CV-35)

The app is one container: the website, the API and the models. It listens on port 7860.
Nothing is downloaded when it starts, and no photo is saved.

## Run it on your computer

You need Docker. The first build downloads several files, so it is slow.

```bash
bash run_app.sh               # CPU, http://localhost:7860
bash run_app.sh --port 7861   # if port 7860 is already used
bash run_app.sh --gpu         # NVIDIA GPU, with the NVIDIA Container Toolkit
docker rm -f retouche-image   # stop
```

The GPU version was **not tested**: we had no computer with an NVIDIA GPU.

## What we measured

CPU version, on a laptop (Intel i5-10310U) that was also running other programs. One
removal = find the object with a box, then erase it.

| | No limit | 2 CPUs, 4 GB (like Azure below) |
|---|---|---|
| First removal (loads the models) | 16 s | 22 s |
| Small photo, 640 px, median of 5 | 6.6 s | 11.3 s |
| Photo of 12 megapixels | 21 s | 32 s |
| 5 users at the same time, small photos | 36 s for all | 53 s for all |

| Memory of the app | |
|---|---|
| Before the first request | 0.04 GB |
| Models loaded, at rest | 0.7 GB |
| Highest value in the tests above | 1.9 GB |
| 5 users at the same time, 25 megapixels each | reached the 4 GB limit, was not stopped |

Each of the 5 users received their own result. The last test was interrupted after 4 of
the 5 results, because the laptop itself had no memory left. Do not repeat it on a
computer with 16 GB or less. Azure processors are different: speed there is not measured.

## Azure Container Apps

### 1. Give the app enough resources (once)

Do this **before** the first deployment of this version: the old settings may be too
small for the models.

```bash
az containerapp update \
  --name retouche-image-app \
  --resource-group rg-retouche-image \
  --cpu 2.0 --memory 4.0Gi \
  --min-replicas 0 --max-replicas 1
```

- **Why 4 GB:** the highest value in normal use is 1.9 GB, so 2 GB would be too close.
  4 GB leaves room for several large photos.
- **Why 2 CPUs:** on the Consumption plan, CPU and memory go in fixed pairs (1.0 with
  2 GB, 1.5 with 3 GB, 2.0 with 4 GB). 2.0 and 4 GB is also the maximum of a
  "Consumption only" environment.
- **Why 1 replica at most:** it limits the cost. The app keeps nothing between requests,
  so more replicas would also work.

The "CD" workflow only changes the image, so these settings stay.

### 2. Choose between 0 and 1 minimum replica

| `--min-replicas` | Effect |
|---|---|
| `0` (advised) | The app stops after 5 minutes without visitors and then costs nothing. The next visitor waits while it starts, and the first removal is slower. The time to start on Azure is not measured. |
| `1` | Always ready, but billed all month, at a lower rate when nobody uses it. |

Each subscription has a free amount per month: 180,000 vCPU-seconds and 360,000
GiB-seconds. With 2 CPUs and 4 GB, this is **25 hours** of running time. One replica that
always runs needs about 730 hours. Before a demonstration, set `1`, then go back to `0`.

### 3. Deploy

Deployment is never automatic:

1. Merge the pull request into `main`.
2. On GitHub: **Actions** > **CD - Continuous Deployment** > **Run workflow**, on `main`.
3. Open the address of the app and erase one object.

If something is wrong, read the logs:

```bash
az containerapp logs show --name retouche-image-app \
  --resource-group rg-retouche-image --follow
```

## Plan B: Hugging Face Spaces

**It is no longer free for us.** The "CPU Basic" machine (2 CPUs, 16 GB) has no hourly
cost, but creating a Docker Space needs a paid plan: PRO, 9 $ per month for a personal
account. The Space also sleeps when nobody uses it.

Our image follows their rules (port 7860, user 1000). If the image on GHCR is public, the
Space needs only two files. This was **not tested**.

`README.md`:

```yaml
---
title: IntelliRetouch
sdk: docker
app_port: 7860
---
```

`Dockerfile`:

```dockerfile
FROM ghcr.io/computer-vision-project-ensa/retouche-image:latest
```

## Known limits

- **Speed:** on CPU, one removal takes several seconds, more for a large photo.
- **One calculation at a time:** 4 more requests can wait, the next ones receive "busy"
  (503). Azure also stops any request after 240 seconds.
- **Photos:** JPEG or PNG, 15 MB and 25 megapixels at most.
- **No login and no limit per user:** anyone with the address can use the app, and so use
  the free amount. `--max-replicas 1` limits the cost.
- **"Arrêter" in the editor** stops the wait in the browser, not the calculation on the
  server.

## Sources (read on 28 December 2026)

- [CPU and memory pairs, image size](https://learn.microsoft.com/en-us/azure/container-apps/containers)
- [Replicas and scaling](https://learn.microsoft.com/en-us/azure/container-apps/scale-app)
- [240-second limit](https://learn.microsoft.com/en-us/azure/container-apps/ingress-overview)
- [Azure free amount](https://azure.microsoft.com/en-us/pricing/details/container-apps/)
- [Hugging Face Spaces](https://huggingface.co/docs/hub/spaces-overview),
  [prices](https://huggingface.co/pricing)

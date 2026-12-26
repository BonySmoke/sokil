# Sandbox for reading third-party datasets. Network access is available only
# while the image builds, to install the job's pinned requirements. run.sh
# starts the container with no network, a read-only root filesystem, the job's
# script folder and the source mounted read-only, and an unprivileged user.
FROM python:3.13.13-slim

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

WORKDIR /job
ENTRYPOINT ["python", "-I"]

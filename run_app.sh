#!/usr/bin/env bash
# Build the app and start it on this computer.
#
#   bash run_app.sh               CPU, http://localhost:7860
#   bash run_app.sh --gpu         NVIDIA GPU (needs the NVIDIA Container Toolkit)
#   bash run_app.sh --port 8000   another port

set -euo pipefail

NAME=retouche-image
PORT=7860
IMAGE=$NAME:cpu
TORCH=cpu
RUN_OPTIONS=()

fail() {
    echo "Error: $*" >&2
    exit 1
}

while [ $# -gt 0 ]; do
    case "$1" in
        --gpu)
            IMAGE=$NAME:gpu
            TORCH=cu132
            RUN_OPTIONS=(--gpus all)
            ;;
        --port)
            PORT=${2:-}
            [[ $PORT =~ ^[0-9]{1,5}$ ]] || fail "--port needs a number, like --port 8000."
            shift
            ;;
        -h | --help)
            sed -n '2,6s/^# \{0,1\}//p' "$0"
            exit 0
            ;;
        *) fail "unknown option '$1'. Try: bash run_app.sh --help" ;;
    esac
    shift
done

cd "$(dirname "$0")"

command -v docker >/dev/null ||
    fail "Docker is not installed. See https://docs.docker.com/get-docker/"
docker info >/dev/null 2>&1 ||
    fail "Docker is installed but does not answer. Start it, or check your permissions."

# The app started by this script before does not count: it is replaced below.
if [ -z "$(docker ps -q --filter "name=^$NAME\$" --filter "publish=$PORT")" ] &&
    (: <"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
    fail "port $PORT is already used. Choose another one: bash run_app.sh --port 7861"
fi

echo "Building the image. The first time, this downloads several files and is slow."
docker build --build-arg "TORCH=$TORCH" --tag "$IMAGE" .

docker rm --force "$NAME" >/dev/null 2>&1 || true
# 127.0.0.1: the app is visible from this computer only.
docker run --detach --name "$NAME" --publish "127.0.0.1:$PORT:7860" \
    ${RUN_OPTIONS[@]+"${RUN_OPTIONS[@]}"} "$IMAGE" >/dev/null

echo "Waiting for the app..."
for _ in {1..60}; do
    if docker exec "$NAME" python -c \
        "import urllib.request as r; r.urlopen('http://127.0.0.1:7860/api/health', timeout=2)" \
        >/dev/null 2>&1; then
        echo
        echo "The app is ready: http://localhost:$PORT"
        echo "Logs: docker logs -f $NAME"
        echo "Stop: docker rm -f $NAME"
        exit 0
    fi
    [ -n "$(docker ps -q --filter "name=^$NAME\$")" ] || break
    sleep 1
done
docker logs --tail 30 "$NAME" >&2
fail "the app did not start. Its last messages are above."

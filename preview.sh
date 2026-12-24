#!/usr/bin/env bash
# Launch the bundled TrafficCamNet preview from the laptop or the DeepStream container.
set -euo pipefail
cd -- "$(dirname -- "$0")"

if [[ ! -r /opt/nvidia/deepstream/deepstream/samples/streams/sample_720p.mp4 ]]; then
    if [[ -e /.dockerenv || -e /run/.containerenv ]]; then
        echo "DeepStream sample video is missing from this container." >&2
        exit 1
    fi

    docker_cmd=(docker)
    if ! docker info >/dev/null 2>&1; then
        docker_cmd=(sudo docker)
    fi
    name="factorycv-preview-${UID}"
    if ! "${docker_cmd[@]}" container inspect "$name" >/dev/null 2>&1; then
        "${docker_cmd[@]}" run -d --name "$name" --gpus all --network host \
            --device=/dev/nvidia0 --device=/dev/nvidiactl --device=/dev/nvidia-uvm \
            -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
            -v "$PWD:/workspace/FactoryCV" -w /workspace/FactoryCV \
            factory-cv:latest sleep infinity >/dev/null
    elif [[ $("${docker_cmd[@]}" inspect --format '{{.State.Running}}' "$name") != true ]]; then
        "${docker_cmd[@]}" start "$name" >/dev/null
    fi
    echo "Using container $name. Press Ctrl+C to stop the preview."
    exec "${docker_cmd[@]}" exec -it "$name" ./preview.sh
fi

export PYTHONPATH="/opt/factorycv-python${PYTHONPATH:+:$PYTHONPATH}"
if ! python3 -c 'import flask, flask_cors, cv2' 2>/dev/null; then
    echo "Installing preview dependencies in this container..."
    python3 -m pip install --upgrade --target /opt/factorycv-python -r requirements.txt
fi
python3 -c 'import flask, flask_cors, cv2, pyds'
exec python3 main.py --real --profile profiles/trafficcamnet_test.json --no-display --db /tmp/trafficcamnet-test.db

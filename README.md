# FactoryCV

FactoryCV turns camera feeds into a searchable record of safety events. A supervisor can see which camera raised an alert, when it happened, and which rule triggered it, then review the event in a browser. Video processing and event storage run on the local machine.

Consider a worker who steps into a restricted loading bay and stays there for 12 seconds. At 30 frames per second, the camera captures 360 frames of the same incident. FactoryCV records the first violation and limits repeat alerts to once every five seconds. If a different rule is triggered during that interval, it gets its own alert immediately.

[Run the demo](#run-the-demo) · [See the results](#measured-results) · [Configure a camera](#configure-a-camera) · [Reproduce the experiments](#reproduce-the-experiments)

![FactoryCV Live View showing tracked objects in NVIDIA’s TrafficCamNet sample](research/figures/traffic-preview.png)

*Live View during the single-camera GPU test. The sample video ships with DeepStream, so you can try the pipeline without a camera or a recording of your own.*

## What you can monitor

| Use case | What the system checks | What you need |
| --- | --- | --- |
| Restricted areas | A tracked person enters a marked area or is present outside operating hours. | A person detector, a zone polygon, and the access rule. |
| Staffed workstations | A station stays empty longer than the allowed interval. | A zone and an absence threshold in seconds. |
| Crowding | The number of people in a zone exceeds its configured limit. | A person detector and a limit for that zone. |
| Protective equipment | A classifier reports missing PPE, a hair covering, or gloves. | A compatible classifier and label mapping for the site. |
| Handwashing stations | A tracked person leaves the marked area before the minimum visit time. | A station polygon and a minimum duration. This measures time in the area, not washing technique. |

The [traffic profile](profiles/trafficcamnet_test.json) demonstrates detection, tracking, live preview, and queries. The [food factory profile](profiles/food_factory.json) is a configuration example. Supply the site-specific models and labels before using it for hygiene checks.

## How it works

![DeepStream decodes, detects, tracks, and optionally classifies objects. Per-camera rules write events to SQLite while the preview buffer streams frames to the dashboard.](research/figures/detailed-architecture.png)

- **Rules belong to each camera.** A JSON profile can give a loading bay restricted access and a packing station a staffing rule. Both use the same inference pipeline. The rule implementations live in [use_cases](use_cases/).
- **Zones stay tied to the camera view.** The pipeline reads metadata before DeepStream combines the feeds into a grid. It tests the bottom center of each person’s bounding box against a polygon in that camera’s coordinate system.
- **Repeated events share a cooldown.** The key combines camera ID, tracker ID, event type, and zone. A new event type or a different zone can trigger an immediate alert even when the same person is involved.
- **Operators can search local records.** Common questions use built-in patterns. For other questions, the optional Ollama integration sends the question, schema, and checklist context to a local model. SQLite restricts the query path to read-only `SELECT` statements.

The Flask dashboard shows the latest annotated frame for each camera over MJPEG. It also provides a detection log, alert acknowledgement, person tracking history, analytics, and a query view. Event history lives in SQLite, so reviewing past events does not require replaying the video.

## Measured results

### Single-camera GPU run

The test used NVIDIA DeepStream 7.0, TrafficCamNet, and the NvDCF tracker on a GeForce RTX 3050 6 GB Laptop GPU with driver 595.99.02. The benchmark processed the sample once without a browser connected. The run included a TensorRT engine rebuild.

| Measurement | Result |
| --- | ---: |
| Source duration | 48.067 s |
| Frames processed | 1,442 |
| Startup to first frame | 54.751 s |
| First frame through shutdown | 7.240 s |
| Total elapsed time | 61.992 s |
| Throughput after startup | **199.16 FPS** |
| Distinct person tracker IDs | **47** |

After startup, the pipeline processed the clip at **6.64× its playback rate**. Including startup, the run took longer than the clip. The 47 IDs count tracks. A person who leaves and reappears can receive a new ID.

### Alert persistence experiment

We fed the checklist 360 synthetic observations of one tracked person over 12 seconds. Each of the four conditions ran three times, with identical results across repeats.

| Input sequence | Writes without cooldown | Writes with cooldown | First record of the new event |
| --- | ---: | ---: | --- |
| Missing PPE throughout | 360 | 3 | No change in event type |
| Missing PPE, then missing hair covering at frame 90 | 360 | 3 | Frame 90 |

The cooldown reduced alert writes by **99.17%** in both sequences. The second sequence shows why the event type matters. The rule changed three seconds in, while the original five-second cooldown was still active.

These experiments measure single-stream processing speed and alert handling. Factory-floor PPE accuracy, false alarm rates, and throughput with multiple simultaneous cameras still need field testing.

## Run the demo

### GPU preview with NVIDIA’s sample clip

Use an x86-64 Linux machine with an NVIDIA GPU, a working NVIDIA driver, Docker, and the NVIDIA Container Toolkit. Check that `nvidia-smi` works on the host. The launcher expects GPU 0 and uses host networking.

```bash
git clone https://github.com/AmanKumarChouhan/FactoryCV.git
cd FactoryCV
curl -fLO https://github.com/NVIDIA-AI-IOT/deepstream_python_apps/releases/download/v1.1.11/pyds-1.1.11-py3-none-linux_x86_64.whl
docker build -t factory-cv:latest .
./preview.sh
```

The Dockerfile installs the [DeepStream 7.0 Python bindings](https://github.com/NVIDIA-AI-IOT/deepstream_python_apps/releases/tag/v1.1.11) downloaded above. Use `sudo docker build` if Docker requires elevated privileges on your machine.

1. Wait for `Dashboard listening`, then open [http://127.0.0.1:5000](http://127.0.0.1:5000). The first run can take longer while TensorRT builds its engine.
2. Open **Live View** and look for **Traffic Sample**. The video loops until you stop it.
3. Check **Person Log** for tracks. In **Query**, try “How many people are currently inside?” The answer counts records marked inside in the database. The traffic sample has no configured safety zones, so the detection and alert logs can stay empty.
4. Press `Ctrl+C` in the terminal to stop the preview. Run `./preview.sh` again to reuse the container and its cached engine.

The preview stores its database at `/tmp/trafficcamnet-test.db` inside the container. The dashboard listens on all interfaces and has no built-in login. Use it on a trusted network. The browser loads fonts and icons from Google Fonts.

### Dashboard demo without a GPU

From the project directory, use a Python 3.10 virtual environment to explore the dashboard with simulated records. This mode runs without the NVIDIA image or model files.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 main.py --simulate --db demo.db
```

Open [the dashboard](http://127.0.0.1:5000) and try “Which camera has the most violations?” or “Show detections today”.

## Configure a camera

Copy `profiles/trafficcamnet_test.json` to `profiles/site.local.json`. Set `loop_sample` to `false` for a live source. Replace the first camera in `cameras` with an entry like this, using an RTSP address reachable from the container.

```json
{
  "id": 0,
  "name": "Loading bay",
  "uri": "rtsp://camera.example.com/stream",
  "checklists": {
    "safety_security": {
      "zones": [
        {
          "name": "Dispatch lane",
          "polygon": [[0.15, 0.2], [0.85, 0.2], [0.85, 0.9], [0.15, 0.9]],
          "crowd_threshold": 4,
          "operating_hours": ["06:00", "22:00"]
        }
      ]
    }
  }
}
```

This example alerts when a fifth person enters the lane or someone is present outside the stated hours. Coordinates range from 0 to 1 relative to the camera frame. Give each camera a unique integer ID and each zone a unique name. Model configuration paths resolve relative to the profile file. Keep credentials in local profiles, which Git ignores.

After the first preview, stop playback and run the new profile in the same container from the host terminal. The bind mount keeps `site.db` in the project directory.

```bash
docker exec -it "factorycv-preview-${UID}" python3 main.py \
  --real --profile profiles/site.local.json --no-display --db site.db
```

For queries, set `nlq_mode` in the profile to `regex` for built-in patterns, `llm` for Ollama, or `auto` to try patterns first. The default local model is `qwen2.5:3b` at `127.0.0.1:11434`. You can override its name with `ollama_model`.

## Reproduce the experiments

**Alert persistence.** Run the following from the repository root with Python 3. It uses a temporary SQLite database and requires no GPU.

```bash
python3 research/measure_events.py
```

**GPU timing.** Stop the preview with `Ctrl+C`, then run the benchmark in the retained container. Use `sudo docker exec` if needed.

```bash
docker exec -it "factorycv-preview-${UID}" python3 research/measure_clip.py
```

The script checks for end-of-stream and prints JSON with the hardware, frame count, timing intervals, throughput, and distinct tracker IDs. Record whether TensorRT built or reused the engine when comparing startup times. A run immediately after the preview will usually reuse it.

## Code guide

| File | Responsibility |
| --- | --- |
| [main.py](main.py) | Starts the dashboard and selects simulation or real inference. |
| [pipeline.py](pipeline.py) | Builds the GStreamer pipeline, processes per-camera metadata, and applies the event cooldown. |
| [client_profile.py](client_profile.py) | Validates camera settings and loads registered checklists. |
| [safety_security.py](use_cases/safety_security.py) and [food_hygiene.py](use_cases/food_hygiene.py) | Evaluate zone, occupancy, equipment, and hygiene rules. |
| [database.py](database.py) and [nlq_engine.py](nlq_engine.py) | Store events and translate questions into read-only queries. |
| [dashboard.py](dashboard.py), [video_feed.py](video_feed.py), and [dashboard.html](templates/dashboard.html) | Serve the operator interface, JSON endpoints, live alerts, and camera previews. |

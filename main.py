#!/usr/bin/env python3
"""
FactoryCV — Main Entry Point
Integrates the DeepStream PPE & Hair Mask Pipeline with the Security Dashboard
and SQLite Event Database.
"""

import argparse
import logging
import os
import signal
import sys
import threading
import time

from client_profile import load_profile
from database import FactoryDB
from video_feed import VideoFeed

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("FactoryCV")

pipeline_instance = None


def signal_handler(sig, frame):
    logger.info("Shutdown signal received. Stopping pipeline...")
    global pipeline_instance
    if pipeline_instance:
        pipeline_instance.stop()
    sys.exit(0)


def start_dashboard(host="0.0.0.0", port=5000, db=None, profile=None, feed=None):
    from dashboard import app, _start_alert_poller
    from werkzeug.serving import make_server

    app.config.update(FACTORY_DB=db, FACTORY_PROFILE=profile or {}, VIDEO_FEED=feed)
    server = make_server(host, port, app, threaded=True)
    _start_alert_poller()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger.info("Dashboard listening at http://127.0.0.1:%s", server.server_port)


def main():
    parser = argparse.ArgumentParser(
        description="FactoryCV: Factory Security System with DeepStream PPE & Hair Mask Detection"
    )
    parser.add_argument(
        "-i", "--sources",
        nargs="+",
        default=["file:///opt/nvidia/deepstream/deepstream/samples/streams/sample_720p.mp4"],
        help="Input video URIs (file://... or rtsp://...)"
    )
    parser.add_argument(
        "--simulate",
        action="store_true",
        default=True,
        help="Run in simulation mode (generates live PPE violations & logs without GPU weights)"
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="Run real DeepStream GStreamer pipeline with hardware inference"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        default=False,
        help="Disable video display output (use fakesink)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port for the security dashboard web UI"
    )
    parser.add_argument(
        "--db",
        type=str,
        default="factory_security.db",
        help="Path to SQLite database file"
    )

    parser.add_argument("--profile", help="Client profile JSON defining cameras and checklists")
    args = parser.parse_args()
    try:
        profile = load_profile(args.profile) if args.profile else {}
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        parser.error(f"Invalid profile: {error}")
    if args.profile and not args.real:
        parser.error("--profile requires --real")
    if profile:
        args.sources = [camera["uri"] for camera in profile["cameras"]]
    elif args.real:
        profile = {"cameras": [
            {"id": index, "name": f"Camera-{index}", "uri": uri,
             "checklists": {"food_hygiene": {}}}
            for index, uri in enumerate(args.sources)
        ]}
    feed = VideoFeed() if args.real else None

    # Determine simulation vs real mode
    is_simulation = not args.real

    # Initialize SQLite Database
    logger.info(f"Initializing SQLite database at: {args.db}")
    db = FactoryDB(args.db)

    # Register OS signals for clean exit
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    try:
        start_dashboard(port=args.port, db=db, profile=profile, feed=feed)
    except ImportError as error:
        if args.real:
            parser.exit(1, f"Dashboard startup failed: {error}\nInstall dependencies with python3 -m pip install -r requirements.txt\n")
        logger.warning("Dashboard unavailable: %s", error)

    # Launch DeepStream / Simulation Pipeline
    try:
        from pipeline import FactoryPipeline

        config = {
            "simulate": is_simulation,
            "no_display": args.no_display,
            "pgie_config": os.path.join(os.path.dirname(__file__), "config", "pgie_config.txt"),
            "sgie_config": os.path.join(os.path.dirname(__file__), "config", "sgie_ppe_config.txt"),
            "tracker_config": os.path.join(os.path.dirname(__file__), "config", "tracker_config.txt"),
            **profile,
        }

        logger.info(f"Initializing Factory Pipeline (Simulation Mode: {is_simulation})")
        global pipeline_instance
        pipeline_instance = FactoryPipeline(sources=args.sources, db=db, config=config, video_feed=feed)
        pipeline_instance.build_pipeline()
        pipeline_instance.start()

    except ImportError as e:
        if args.real:
            parser.exit(1, f"Real mode requires GStreamer and DeepStream pyds: {e}\n")
        logger.warning(f"GStreamer/pyds not found in current environment: {e}")
        logger.info("Entering standalone database & dashboard simulator loop...")
        # Fallback simulator if GStreamer GLib isn't available outside docker
        import random
        cameras = ["Camera-Entrance", "Camera-Floor-A", "Camera-Floor-B", "Camera-Exit"]
        logger.info("Simulating factory detection events into SQLite...")
        frame = 0
        try:
            while True:
                time.sleep(1.5)
                frame += 30
                cam_id = random.randint(0, len(cameras) - 1)
                cam_name = cameras[cam_id]
                person_id = random.randint(101, 125)

                has_ppe = random.random() > 0.3
                has_hair = random.random() > 0.25

                if not has_ppe and not has_hair:
                    status = "violation"
                    det_type = "both_missing"
                elif not has_ppe:
                    status = "violation"
                    det_type = "ppe_missing"
                elif not has_hair:
                    status = "violation"
                    det_type = "hair_mask_missing"
                else:
                    status = "compliant"
                    det_type = "compliant"

                det_id = db.log_detection(
                    camera_id=cam_id,
                    camera_name=cam_name,
                    person_id=person_id,
                    detection_type=det_type,
                    ppe_detected=has_ppe,
                    hair_mask_detected=has_hair,
                    confidence=round(random.uniform(0.85, 0.99), 2),
                    frame_number=frame,
                    status=status
                )

                if status == "violation":
                    db.log_alert(
                        alert_type="PPE/Mask Violation",
                        camera_name=cam_name,
                        description=f"Person #{person_id} violation ({det_type}) at {cam_name}",
                        detection_id=det_id
                    )

                db.update_person_tracking(
                    person_id=person_id,
                    camera_id=cam_id,
                    camera_name=cam_name,
                    is_entry=(cam_id == 0)
                )
                if status == "violation":
                    db.increment_violations(person_id, cam_id)
        except KeyboardInterrupt:
            logger.info("Exiting simulation.")


if __name__ == "__main__":
    main()

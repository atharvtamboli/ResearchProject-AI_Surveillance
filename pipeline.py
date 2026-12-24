#!/usr/bin/env python3

################################################################################
# FactoryCV - DeepStream Inference Pipeline
# PPE and Hair Mask Detection for Factory Security
#
# Pipeline architecture:
#   sources → nvstreammux → nvinfer (PGIE: person detection)
#          → nvtracker → nvinfer (SGIE: PPE classification)
#          → nvmultistreamtiler → nvvideoconvert → nvdsosd → sink
################################################################################

import sys
import os
import platform
import math
import time
import random
import logging
from datetime import datetime
from threading import Lock

from client_profile import checklist_class

# Add DeepStream python bindings and common utilities to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'deepstream_python_apps', 'apps'))
sys.path.append('/opt/nvidia/deepstream/deepstream/lib')

import gi
import configparser
gi.require_version('Gst', '1.0')
from gi.repository import GLib, Gst

logger = logging.getLogger("FactoryCV.Pipeline")

# ---------------------------------------------------------------------------
# Class ID mapping (configurable via config dict)
# ---------------------------------------------------------------------------
CLASS_ID_PERSON = 0
CLASS_ID_PPE_VEST = 1
CLASS_ID_HARD_HAT = 2
CLASS_ID_HAIR_MASK = 3
CLASS_ID_NO_PPE = 4
CLASS_ID_NO_HAIR_MASK = 5

CLASS_LABELS = {
    CLASS_ID_PERSON: "Person",
    CLASS_ID_PPE_VEST: "PPE_Vest",
    CLASS_ID_HARD_HAT: "Hard_Hat",
    CLASS_ID_HAIR_MASK: "Hair_Mask",
    CLASS_ID_NO_PPE: "No_PPE",
    CLASS_ID_NO_HAIR_MASK: "No_Hair_Mask",
}

# ---------------------------------------------------------------------------
# Pipeline defaults
# ---------------------------------------------------------------------------
MUXER_OUTPUT_WIDTH = 1920
MUXER_OUTPUT_HEIGHT = 1080
MUXER_BATCH_TIMEOUT_USEC = 33000
TILED_OUTPUT_WIDTH = 1280
TILED_OUTPUT_HEIGHT = 720
GST_CAPS_FEATURES_NVMM = "memory:NVMM"
OSD_PROCESS_MODE = 0
OSD_DISPLAY_TEXT = 1

# ---------------------------------------------------------------------------
# Simulation configuration
# ---------------------------------------------------------------------------
SIMULATED_CAMERAS = [
    "Camera-Entrance",
    "Camera-Floor-A",
    "Camera-Floor-B",
    "Camera-Exit",
]

SIMULATION_COMPLIANCE_RATE = 0.80  # 80% compliant, 20% violations
SIMULATION_MAX_PERSON_ID = 50
SIMULATION_INTERVAL_MS_MIN = 1000
SIMULATION_INTERVAL_MS_MAX = 3000


# ============================================================================
# Helper: GStreamer bus callback
# ============================================================================
def _bus_call(bus, message, factory):
    """Handle GStreamer bus messages."""
    t = message.type
    if t == Gst.MessageType.EOS:
        logger.info("End-of-stream")
        factory._reached_eos = True
        factory.loop.quit()
    elif t == Gst.MessageType.WARNING:
        err, debug = message.parse_warning()
        logger.warning("GStreamer warning: %s: %s", err, debug)
    elif t == Gst.MessageType.ERROR:
        err, debug = message.parse_error()
        logger.error("GStreamer error: %s: %s", err, debug)
        factory.loop.quit()
    return True


# ============================================================================
# Helper: decodebin callbacks (same pattern as deepstream-test3)
# ============================================================================
def _cb_newpad(decodebin, decoder_src_pad, data):
    """Callback for new pads created by decodebin."""
    logger.debug("In cb_newpad")
    caps = decoder_src_pad.get_current_caps()
    if not caps:
        caps = decoder_src_pad.query_caps()
    gststruct = caps.get_structure(0)
    gstname = gststruct.get_name()
    source_bin = data
    features = caps.get_features(0)

    if gstname.find("video") != -1:
        if features.contains("memory:NVMM"):
            bin_ghost_pad = source_bin.get_static_pad("src")
            if not bin_ghost_pad.set_target(decoder_src_pad):
                logger.error("Failed to link decoder src pad to source bin ghost pad")
        else:
            logger.error("Decodebin did not pick nvidia decoder plugin")


def _decodebin_child_added(child_proxy, obj, name, user_data):
    """Callback for decodebin child elements."""
    logger.debug("Decodebin child added: %s", name)
    if name.find("decodebin") != -1:
        obj.connect("child-added", _decodebin_child_added, user_data)
    if "source" in name:
        source_element = child_proxy.get_by_name("source")
        if source_element and source_element.find_property('drop-on-latency') is not None:
            obj.set_property("drop-on-latency", True)


# ============================================================================
# FactoryPipeline
# ============================================================================
class FactoryPipeline:
    """
    DeepStream pipeline for PPE and hair-mask detection in a factory setting.

    Supports two modes:
      • **Real mode** – full GStreamer/DeepStream pipeline with nvinfer,
        nvtracker, and OSD probe for live or file-based video streams.
      • **Simulation mode** – generates synthetic detection events via a
        GLib timeout so the dashboard and database can be tested without
        a GPU or model weights.

    Parameters
    ----------
    sources : list[str]
        List of input URIs (``rtsp://…`` or ``file://…``).
    db : FactoryDB
        Database instance for logging detections, alerts, and person tracking.
    config : dict
        Runtime configuration.  Recognised keys:

        - ``simulate`` (bool): enable simulation mode (default ``False``)
        - ``no_display`` (bool): use fakesink instead of video renderer
        - ``pgie_config`` (str): path to primary GIE config file
        - ``sgie_config`` (str): path to secondary GIE config file
        - ``tracker_config`` (str): path to tracker config file
        - ``class_ids`` (dict): override for class-ID mapping
        - ``muxer_width`` / ``muxer_height``: streammux resolution
        - ``tiler_width`` / ``tiler_height``: tiler output resolution
    """

    def __init__(self, sources, db, config=None, video_feed=None):
        self.sources = sources or []
        self.db = db
        self.config = config or {}
        self.video_feed = video_feed
        self._preview_at = {}
        self._preview_error = False

        self.simulate = self.config.get("simulate", False)
        self.no_display = self.config.get("no_display", False)

        # Class-ID mapping (overridable)
        self.class_ids = self.config.get("class_ids", {
            "person": CLASS_ID_PERSON,
            "ppe_vest": CLASS_ID_PPE_VEST,
            "hard_hat": CLASS_ID_HARD_HAT,
            "hair_mask": CLASS_ID_HAIR_MASK,
            "no_ppe": CLASS_ID_NO_PPE,
            "no_hair_mask": CLASS_ID_NO_HAIR_MASK,
        })

        # GStreamer state
        self.pipeline = None
        self.loop = None
        self._sim_timer_id = None
        self._lock = Lock()

        self._cameras = self.config.get("cameras") or [
            {"id": index, "name": f"Camera-{index}", "checklists": {"food_hygiene": {}}}
            for index in range(len(self.sources))
        ]
        self._checklists = [
            [(checklist_class(key)(options), {}) for key, options in camera.get("checklists", {}).items()]
            for camera in self._cameras
        ]
        self._cooldown = {}
        self._cooldown_prune_at = 0

        logger.info(
            "FactoryPipeline created — %s mode, %d source(s)",
            "SIMULATION" if self.simulate else "REAL",
            len(self.sources),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def build_pipeline(self):
        """Construct the full GStreamer pipeline (or prepare simulation)."""
        Gst.init(None)

        if self.simulate:
            logger.info("Building pipeline in SIMULATION mode")
            self._build_simulation()
        else:
            logger.info("Building real DeepStream pipeline")
            self._build_real_pipeline()

    def start(self):
        """Start the pipeline / simulation loop."""
        if self.simulate:
            self._start_simulation()
        else:
            self._start_real_pipeline()

    def stop(self):
        """Stop the pipeline / simulation loop gracefully."""
        logger.info("Stopping pipeline …")
        if self.simulate:
            self._stop_simulation()
        else:
            if self.pipeline:
                self.pipeline.set_state(Gst.State.NULL)
            if self.loop and self.loop.is_running():
                self.loop.quit()
        logger.info("Pipeline stopped")

    # ------------------------------------------------------------------
    # Real pipeline construction
    # ------------------------------------------------------------------
    def _build_real_pipeline(self):
        """Create the full DeepStream pipeline with nvinfer + tracker."""
        import pyds  # noqa: F811 – imported here so simulation mode works without pyds

        self.pipeline = Gst.Pipeline()
        if not self.pipeline:
            raise RuntimeError("Unable to create Pipeline")

        number_sources = len(self.sources)
        is_live = False

        # --- streammux ---
        streammux = Gst.ElementFactory.make("nvstreammux", "Stream-muxer")
        if not streammux:
            raise RuntimeError("Unable to create NvStreamMux")
        self.pipeline.add(streammux)

        # --- source bins ---
        for i, uri in enumerate(self.sources):
            if uri.startswith("rtsp://"):
                is_live = True
            source_bin = self._create_source_bin(i, uri)
            if not source_bin:
                raise RuntimeError(f"Unable to create source bin for {uri}")
            self.pipeline.add(source_bin)
            padname = "sink_%u" % i
            sinkpad = streammux.request_pad_simple(padname)
            srcpad = source_bin.get_static_pad("src")
            if not sinkpad or not srcpad:
                raise RuntimeError("Unable to create mux pads")
            srcpad.link(sinkpad)

        # --- queues (for async handoff between elements) ---
        queues = []
        for qi in range(6):
            q = Gst.ElementFactory.make("queue", f"queue{qi}")
            if not q:
                raise RuntimeError(f"Unable to create queue{qi}")
            self.pipeline.add(q)
            queues.append(q)

        # --- primary inference (person detector) ---
        pgie = Gst.ElementFactory.make("nvinfer", "primary-inference")
        if not pgie:
            raise RuntimeError("Unable to create primary nvinfer")

        pgie_config_path = self.config.get(
            "pgie_config",
            os.path.join(os.path.dirname(__file__), "config", "pgie_config.txt"),
        )
        pgie.set_property("config-file-path", pgie_config_path)
        pgie.set_property("batch-size", number_sources)

        # --- tracker ---
        tracker = Gst.ElementFactory.make("nvtracker", "tracker")
        if not tracker:
            raise RuntimeError("Unable to create nvtracker")

        tracker_config_path = self.config.get(
            "tracker_config",
            os.path.join(os.path.dirname(__file__), "config", "tracker_config.txt"),
        )
        self._apply_tracker_config(tracker, tracker_config_path)

        # Optional second-stage classifier. A null config uses PGIE labels alone.
        sgie_config_path = self.config.get(
            "sgie_config",
            os.path.join(os.path.dirname(__file__), "config", "sgie_ppe_config.txt"),
        )
        sgie = None
        if sgie_config_path is not None:
            sgie = Gst.ElementFactory.make("nvinfer", "secondary-inference-ppe")
            if not sgie:
                raise RuntimeError("Unable to create secondary nvinfer")
            sgie.set_property("config-file-path", sgie_config_path)

        preview_elements = []
        if self.video_feed is not None:
            import cv2
            self._cv2 = cv2
            convert = Gst.ElementFactory.make("nvvideoconvert", "preview-rgba-convert")
            caps = Gst.ElementFactory.make("capsfilter", "preview-rgba-caps")
            if not convert or not caps:
                raise RuntimeError("Unable to create preview RGBA converter")
            if platform.machine() == "x86_64":
                convert.set_property("nvbuf-memory-type", 3)
            caps.set_property("caps", Gst.Caps.from_string("video/x-raw(memory:NVMM),format=RGBA"))
            preview_elements = [convert, caps]

        # --- tiler ---
        tiler = Gst.ElementFactory.make("nvmultistreamtiler", "nvtiler")
        if not tiler:
            raise RuntimeError("Unable to create tiler")
        tiler_rows = int(math.sqrt(number_sources))
        tiler_columns = int(math.ceil(number_sources / max(tiler_rows, 1)))
        tiler.set_property("rows", tiler_rows)
        tiler.set_property("columns", tiler_columns)
        tiler.set_property("width", self.config.get("tiler_width", TILED_OUTPUT_WIDTH))
        tiler.set_property("height", self.config.get("tiler_height", TILED_OUTPUT_HEIGHT))

        # --- nvvideoconvert ---
        nvvidconv = Gst.ElementFactory.make("nvvideoconvert", "convertor")
        if not nvvidconv:
            raise RuntimeError("Unable to create nvvideoconvert")

        # --- OSD ---
        nvosd = Gst.ElementFactory.make("nvdsosd", "onscreendisplay")
        if not nvosd:
            raise RuntimeError("Unable to create nvosd")
        nvosd.set_property("process-mode", OSD_PROCESS_MODE)
        nvosd.set_property("display-text", OSD_DISPLAY_TEXT)

        # --- sink ---
        if self.no_display:
            sink = Gst.ElementFactory.make("fakesink", "fakesink")
            if sink:
                sink.set_property("enable-last-sample", 0)
                sink.set_property("sync", 0)
        else:
            sink = Gst.ElementFactory.make("nveglglessink", "nvvideo-renderer")
            if not sink:
                # Fallback to fakesink if display not available
                logger.warning("EGL sink unavailable, falling back to fakesink")
                sink = Gst.ElementFactory.make("fakesink", "fakesink")
                if sink:
                    sink.set_property("enable-last-sample", 0)
                    sink.set_property("sync", 0)
        if not sink:
            raise RuntimeError("Unable to create sink element")
        if self.config.get("loop_sample"):
            sink.set_property("sync", True)
        sink.set_property("qos", 0)

        # --- streammux properties ---
        if is_live:
            streammux.set_property("live-source", 1)
        streammux.set_property("width", self.config.get("muxer_width", MUXER_OUTPUT_WIDTH))
        streammux.set_property("height", self.config.get("muxer_height", MUXER_OUTPUT_HEIGHT))
        streammux.set_property("batch-size", number_sources)
        streammux.set_property("batched-push-timeout", MUXER_BATCH_TIMEOUT_USEC)

        inference = [sgie] if sgie is not None else []
        for elem in [pgie, tracker, *inference, *preview_elements, tiler, nvvidconv, nvosd, sink]:
            self.pipeline.add(elem)

        elements = [streammux, queues[0], pgie, queues[1], tracker, queues[2], *inference,
                    queues[3], *preview_elements, tiler, queues[4], nvvidconv, nvosd, queues[5], sink]
        for upstream, downstream in zip(elements, elements[1:]):
            if not upstream.link(downstream):
                raise RuntimeError(f"Unable to link {upstream.name} to {downstream.name}")

        # Evaluate original frame coordinates before tiling.
        probe_element = preview_elements[-1] if preview_elements else queues[3]
        probe_pad = probe_element.get_static_pad("src")
        if not probe_pad:
            raise RuntimeError("Unable to get pre-tiler probe pad")
        probe_pad.add_probe(Gst.PadProbeType.BUFFER, self._checklist_probe, None)

        # --- bus ---
        self.loop = GLib.MainLoop()
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", _bus_call, self)

        logger.info("Real pipeline built successfully (%d sources)", number_sources)

    def _start_real_pipeline(self):
        """Set pipeline to PLAYING and run the main loop."""
        logger.info("Starting real pipeline …")
        for i, camera in enumerate(self._cameras):
            logger.info("  Source %d: %s", i, camera["name"])
        while True:
            self._reached_eos = False
            try:
                if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                    raise RuntimeError("GStreamer could not start playback")
                self.loop.run()
            finally:
                self.pipeline.set_state(Gst.State.NULL)
            if not self._reached_eos or not self.config.get("loop_sample"):
                break
            self._cooldown.clear()
            for checklists in self._checklists:
                for _, state in checklists:
                    state.clear()
            logger.info("Replaying sample. Press Ctrl+C to stop.")

    # ------------------------------------------------------------------
    # Source bin creation (mirrors deepstream-test3 pattern)
    # ------------------------------------------------------------------
    def _create_source_bin(self, index, uri):
        """
        Create a GstBin wrapping a uridecodebin for the given URI.

        Uses the same ghost-pad pattern as ``deepstream_test_3.py``.
        """
        bin_name = "source-bin-%02d" % index
        logger.debug("Creating source bin: %s  uri=%s", bin_name, uri)

        nbin = Gst.Bin.new(bin_name)
        if not nbin:
            logger.error("Unable to create source bin")
            return None

        uri_decode_bin = Gst.ElementFactory.make("uridecodebin", "uri-decode-bin")
        if not uri_decode_bin:
            logger.error("Unable to create uridecodebin")
            return None

        uri_decode_bin.set_property("uri", uri)
        uri_decode_bin.connect("pad-added", _cb_newpad, nbin)
        uri_decode_bin.connect("child-added", _decodebin_child_added, nbin)

        Gst.Bin.add(nbin, uri_decode_bin)
        bin_pad = nbin.add_pad(Gst.GhostPad.new_no_target("src", Gst.PadDirection.SRC))
        if not bin_pad:
            logger.error("Failed to add ghost pad in source bin")
            return None

        return nbin

    # ------------------------------------------------------------------
    # Tracker config helper
    # ------------------------------------------------------------------
    def _apply_tracker_config(self, tracker, config_path):
        """Read tracker INI config and set properties on the tracker element."""
        cfg = configparser.ConfigParser()
        cfg.read(config_path)
        if "tracker" not in cfg:
            logger.warning("Tracker config %s has no [tracker] section", config_path)
            return
        for key in cfg["tracker"]:
            val = cfg.get("tracker", key)
            if key == "tracker-width":
                tracker.set_property("tracker-width", int(val))
            elif key == "tracker-height":
                tracker.set_property("tracker-height", int(val))
            elif key == "gpu-id":
                tracker.set_property("gpu_id", int(val))
            elif key == "ll-lib-file":
                tracker.set_property("ll-lib-file", val)
            elif key == "ll-config-file":
                tracker.set_property("ll-config-file", val)

    # ------------------------------------------------------------------
    # Pre-tiler checklist and preview probe
    # ------------------------------------------------------------------
    @staticmethod
    def _meta_items(node, cast):
        while node is not None:
            try:
                yield cast(node.data)
                node = node.next
            except StopIteration:
                return

    def _normalized_objects(self, frame_meta, pyds):
        id_labels = {value: key for key, value in self.class_ids.items()}
        objects = []
        for meta in self._meta_items(frame_meta.obj_meta_list, pyds.NvDsObjectMeta.cast):
            label = str(meta.obj_label or "").strip().lower().replace("-", "_").replace(" ", "_")
            if self.config.get("class_ids"):
                label = id_labels.get(meta.class_id, label)
            attributes = set()
            for classifier in self._meta_items(meta.classifier_meta_list, pyds.NvDsClassifierMeta.cast):
                for info in self._meta_items(classifier.label_info_list, pyds.NvDsLabelInfo.cast):
                    raw = info.result_label
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    value = raw if isinstance(raw, str) else pyds.get_string(raw) if raw else ""
                    value = value.strip().lower().replace("-", "_").replace(" ", "_")
                    # Prefer explicit classifier labels. Class indices can differ from PGIE.
                    value = value or id_labels.get(info.result_class_id)
                    if value:
                        attributes.add(value)
            rect = meta.rect_params
            objects.append({
                "label": label or id_labels.get(meta.class_id, ""),
                "tracker_id": None if meta.object_id == 2**64 - 1 else int(meta.object_id),
                "confidence": float(meta.confidence),
                "bbox": (rect.left, rect.top, rect.width, rect.height),
                "attributes": attributes,
                "meta": meta,
            })
        if self.config.get("sgie_config", True) is None:
            self._associate_attributes(objects)
        return objects

    @staticmethod
    def _associate_attributes(objects):
        """Assign each supported PGIE attribute to the person containing most of its box."""
        people = [obj for obj in objects if obj["label"] == "person"]
        labels = {"ppe", "ppe_kit", "ppe_vest", "vest", "helmet", "hard_hat", "no_ppe",
                  "no_helmet", "no_vest", "missing_ppe", "hair_mask", "hair_net", "hairnet",
                  "no_hair_mask", "no_hair_net", "no_hairnet", "glove", "gloves", "no_gloves"}
        for obj in objects:
            if obj["label"] not in labels:
                continue
            x, y, width, height = obj["bbox"]
            best, best_overlap = None, 0
            for person in people:
                px, py, pw, ph = person["bbox"]
                if not (px <= x + width / 2 <= px + pw and py <= y + height / 2 <= py + ph):
                    continue
                intersection = (min(x + width, px + pw) - max(x, px)) * (
                    min(y + height, py + ph) - max(y, py)
                )
                overlap = intersection / max(width * height + pw * ph - intersection, 1)
                if overlap > best_overlap:
                    best, best_overlap = person, overlap
            if best is not None:
                best["attributes"].add(obj["label"])

    def _checklist_probe(self, pad, info, _data):
        import pyds

        buffer = info.get_buffer()
        batch = pyds.gst_buffer_get_nvds_batch_meta(hash(buffer)) if buffer else None
        if batch is None:
            return Gst.PadProbeReturn.OK
        now = time.monotonic()
        if now >= self._cooldown_prune_at:
            self._cooldown = {key: when for key, when in self._cooldown.items() if now - when < 5}
            self._cooldown_prune_at = now + 5
        for meta in self._meta_items(batch.frame_meta_list, pyds.NvDsFrameMeta.cast):
            source = meta.source_id
            camera = self._cameras[source]
            frame = {
                "camera_id": camera["id"], "camera_name": camera["name"],
                "frame_number": meta.frame_num, "timestamp": datetime.now(), "monotonic": now,
                "width": self.config.get("muxer_width", MUXER_OUTPUT_WIDTH),
                "height": self.config.get("muxer_height", MUXER_OUTPUT_HEIGHT),
            }
            objects = self._normalized_objects(meta, pyds)
            violations = set()
            for checklist, state in self._checklists[source]:
                try:
                    result = checklist.evaluate(frame, objects, state)
                    violations.update(alert["person_id"] for alert in result["alerts"]
                                      if alert["person_id"] is not None)
                    self._persist_checklist(frame, result)
                except Exception:
                    logger.exception("Checklist %s failed on camera %s", checklist.name, camera["id"])
            if self.video_feed is not None and now >= self._preview_at.get(camera["id"], 0):
                self._preview_at[camera["id"]] = now + 1 / 12
                try:
                    self._publish_preview(pyds, buffer, meta.batch_id, camera, objects, violations)
                    self._preview_error = False
                except Exception:
                    if not self._preview_error:
                        logger.exception("Could not create camera preview")
                        self._preview_error = True
        return Gst.PadProbeReturn.OK

    def _publish_preview(self, pyds, buffer, batch_id, camera, objects, violations):
        cv2 = self._cv2
        surface = pyds.get_nvds_buf_surface(hash(buffer), batch_id)
        try:
            image = cv2.cvtColor(surface, cv2.COLOR_RGBA2BGR)
        finally:
            if platform.machine() == "aarch64":
                pyds.unmap_nvds_buf_surface(hash(buffer), batch_id)
        height, width = image.shape[:2]
        if width > 640:
            image = cv2.resize(image, (640, round(height * 640 / width)))
        scale_x = image.shape[1] / self.config.get("muxer_width", MUXER_OUTPUT_WIDTH)
        scale_y = image.shape[0] / self.config.get("muxer_height", MUXER_OUTPUT_HEIGHT)
        for obj in objects:
            x, y, w, h = obj["bbox"]
            left, top = round(x * scale_x), round(y * scale_y)
            tracker_id = obj["tracker_id"]
            color = (50, 50, 240) if tracker_id in violations else (80, 200, 80)
            cv2.rectangle(image, (left, top), (round((x+w)*scale_x), round((y+h)*scale_y)), color, 2)
            text = obj["label"] if tracker_id is None else f"{obj['label']} #{tracker_id}"
            cv2.putText(image, text, (left, max(12, top - 4)), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
        encoded, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if encoded:
            self.video_feed.publish(camera["id"], jpeg.tobytes())

    def _persist_checklist(self, frame, result):
        camera_id = frame["camera_id"]
        camera_name = frame["camera_name"]
        now = frame["monotonic"]
        timestamp = frame["timestamp"].isoformat()
        # Track people before incrementing the counts on their violations.
        for event in result["tracking_events"]:
            key = (camera_id, event["person_id"], "tracking", None)
            if now - self._cooldown.get(key, -math.inf) >= 5:
                self.db.update_person_tracking(
                    camera_id=camera_id, camera_name=camera_name, timestamp=timestamp, **event,
                )
                self._cooldown[key] = now
        for detection in result["detections"]:
            zone = detection.get("metadata", {}).get("zone_name")
            key = (camera_id, detection["person_id"], detection["detection_type"], zone)
            if now - self._cooldown.get(key, -math.inf) < 5:
                continue
            alerts = [{
                **{key: value for key, value in alert.items() if key != "detection"},
                "timestamp": timestamp, "camera_name": camera_name,
            } for alert in result["alerts"] if alert["detection"] is detection]
            self.db.record_checklist_event({
                **detection, "camera_id": camera_id, "camera_name": camera_name,
                "timestamp": timestamp, "frame_number": frame["frame_number"],
            }, alerts)
            self._cooldown[key] = now

    # ==================================================================
    # SIMULATION MODE
    # ==================================================================
    def _build_simulation(self):
        """Prepare the GLib main loop for simulation (no GStreamer pipeline)."""
        self.loop = GLib.MainLoop()
        logger.info("Simulation mode prepared with %d cameras", len(SIMULATED_CAMERAS))

    def _start_simulation(self):
        """Start generating simulated detection events."""
        logger.info("Starting simulation …")
        interval = random.randint(SIMULATION_INTERVAL_MS_MIN, SIMULATION_INTERVAL_MS_MAX)
        self._sim_timer_id = GLib.timeout_add(interval, self._simulation_tick)
        try:
            self.loop.run()
        except Exception:
            logger.exception("Simulation loop interrupted")

    def _stop_simulation(self):
        """Stop the simulation timer and main loop."""
        if self._sim_timer_id is not None:
            GLib.source_remove(self._sim_timer_id)
            self._sim_timer_id = None
        if self.loop and self.loop.is_running():
            self.loop.quit()

    @staticmethod
    def _ppe_event_type(has_ppe, has_hair_mask):
        if not has_ppe and not has_hair_mask:
            return "both_missing"
        if not has_ppe:
            return "ppe_missing"
        return "compliant" if has_hair_mask else "hair_mask_missing"

    def _record_ppe(self, camera_id, camera_name, person_id, has_ppe, has_hair_mask,
                    confidence, timestamp, frame_number=0, bbox=(0, 0, 0, 0), is_entry=True):
        event_type = self._ppe_event_type(has_ppe, has_hair_mask)
        try:
            detection_id = self.db.log_detection(
                camera_id=camera_id, camera_name=camera_name, person_id=person_id,
                detection_type=event_type, has_ppe=has_ppe, has_hair_mask=has_hair_mask,
                confidence=confidence, timestamp=timestamp, frame_number=frame_number, bbox=bbox,
            )
            self.db.update_person_tracking(
                person_id=person_id, camera_id=camera_id, camera_name=camera_name,
                timestamp=timestamp, is_entry=is_entry,
            )
            if event_type != "compliant":
                self.db.log_alert(
                    alert_type=event_type, camera_name=camera_name, person_id=person_id,
                    violation_type=event_type, detection_id=detection_id, timestamp=timestamp,
                )
                self.db.increment_violations(person_id, camera_id)
        except Exception:
            logger.exception("Could not persist PPE event for camera %s", camera_id)

    def _simulation_tick(self):
        """
        Generate one batch of simulated detection events.

        Called periodically via ``GLib.timeout_add``.  Returns ``False``
        when the loop has been stopped so GLib removes the source;
        otherwise reschedules with a new random interval.
        """
        if self.loop is None or not self.loop.is_running():
            return False  # stop the timer

        timestamp = datetime.now().isoformat()

        # Pick a random camera
        camera = random.choice(SIMULATED_CAMERAS)

        # Generate 1-4 person detections per tick
        num_persons = random.randint(1, 4)
        for _ in range(num_persons):
            person_id = random.randint(1, SIMULATION_MAX_PERSON_ID)
            confidence = round(random.uniform(0.75, 0.99), 2)
            is_compliant = random.random() < SIMULATION_COMPLIANCE_RATE

            if is_compliant:
                has_ppe = True
                has_hair_mask = True
            else:
                # At least one violation
                has_ppe = random.choice([True, False])
                has_hair_mask = random.choice([True, False])
                # Ensure at least one is False
                if has_ppe and has_hair_mask:
                    if random.random() < 0.5:
                        has_ppe = False
                    else:
                        has_hair_mask = False

            is_exit = camera == "Camera-Exit" and random.random() < 0.2
            self._record_ppe(
                SIMULATED_CAMERAS.index(camera), camera, person_id, has_ppe, has_hair_mask,
                confidence, timestamp, is_entry=not is_exit,
            )

        # Reschedule with a new random interval (1-3 seconds)
        interval = random.randint(SIMULATION_INTERVAL_MS_MIN, SIMULATION_INTERVAL_MS_MAX)
        self._sim_timer_id = GLib.timeout_add(interval, self._simulation_tick)
        return False  # Return False so the current timeout source is removed

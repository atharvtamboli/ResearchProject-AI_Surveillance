"""
FactoryCV Security Dashboard — Flask Web Application
=====================================================
Provides a real-time security dashboard with REST API endpoints
for detections, alerts, person tracking, analytics, and natural
language queries.
"""

import json
import queue
import threading
import time

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    stream_with_context,
)

from client_profile import public_profile
from database import FactoryDB
from nlq_engine import NLQEngine

app = Flask(__name__)
app.config.update(FACTORY_DB=None, FACTORY_PROFILE={}, VIDEO_FEED=None)

# ---------------------------------------------------------------------------
# CORS helper
# ---------------------------------------------------------------------------

@app.after_request
def add_cors_headers(response):
    """Add CORS headers to every response."""
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,PUT,DELETE,OPTIONS"
    return response


# ---------------------------------------------------------------------------
# Shared state for SSE broadcast
# ---------------------------------------------------------------------------

_sse_subscribers: list[queue.Queue] = []
_sse_lock = threading.Lock()


def broadcast_alert(alert: dict):
    """Push an alert dict to every connected SSE client."""
    with _sse_lock:
        dead: list[queue.Queue] = []
        for q in _sse_subscribers:
            try:
                q.put_nowait(alert)
            except queue.Full:
                dead.append(q)
        for q in dead:
            _sse_subscribers.remove(q)


# ---------------------------------------------------------------------------
# Background thread: poll DB for new alerts and broadcast via SSE
# ---------------------------------------------------------------------------

def _poll_alerts():
    """Broadcast new alerts in ID order without dropping entries during bursts."""
    db = _get_db()
    last_id = db.execute_query("SELECT COALESCE(MAX(id), 0) AS last_id FROM alerts")[0]["last_id"]
    while True:
        try:
            alerts = db.get_alerts(after_id=last_id, limit=100)
            for alert in alerts:
                broadcast_alert(alert)
                last_id = alert["id"]
        except Exception:
            app.logger.exception("Alert polling failed")
            alerts = []
        if len(alerts) < 100:
            time.sleep(2)


def _start_alert_poller():
    t = threading.Thread(target=_poll_alerts, daemon=True)
    t.start()


# ---------------------------------------------------------------------------
# Database & NLQ helpers
# ---------------------------------------------------------------------------

def _get_db() -> FactoryDB:
    return app.config["FACTORY_DB"] or FactoryDB()


def _get_nlq() -> NLQEngine:
    profile = app.config["FACTORY_PROFILE"]
    context = public_profile(profile, ())["checklists"]
    context = [
        {"name": checklist["name"], "alert_types": checklist["alert_types"]}
        for checklist in context
    ]
    return NLQEngine(_get_db(), domain_context=context, model=profile.get("ollama_model", "qwen2.5:3b"))


# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Render the main dashboard page."""
    return render_template("dashboard.html")


@app.get("/api/profile")
def api_profile():
    return jsonify(public_profile(
        app.config["FACTORY_PROFILE"], NLQEngine.get_suggestions(), app.config["VIDEO_FEED"],
    ))


@app.get("/api/video_feed/<int:cam_id>")
def api_video_feed(cam_id):
    feed = app.config["VIDEO_FEED"]
    if feed is None or not feed.is_live(cam_id):
        return jsonify({"error": "Camera preview is offline"}), 404
    return Response(
        feed.stream(cam_id), mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# API: Detections
# ---------------------------------------------------------------------------

@app.route("/api/detections")
def api_detections():
    """
    Return recent detections as JSON.

    Query params
    ------------
    limit      : int  — max rows (default 100)
    camera_id  : str  — filter by camera
    start_time : str  — ISO-format start
    end_time   : str  — ISO-format end
    status     : str  — detection status filter
    """
    db = _get_db()
    limit = request.args.get("limit", 100, type=int)
    camera_id = request.args.get("camera_id")
    start_time = request.args.get("start_time")
    end_time = request.args.get("end_time")
    status = request.args.get("status")

    try:
        detections = db.get_detections(
            limit=limit,
            camera_id=camera_id,
            start_time=start_time,
            end_time=end_time,
            status=status,
        )
    except TypeError:
        # Fallback: the DB method may not accept all kwargs
        detections = db.get_detections(limit=limit)

    return jsonify(detections)


# ---------------------------------------------------------------------------
# API: Alerts
# ---------------------------------------------------------------------------

@app.route("/api/alerts")
def api_alerts():
    """Return recent alerts as JSON."""
    db = _get_db()
    limit = request.args.get("limit", 50, type=int)
    try:
        alerts = db.get_alerts(limit=limit)
    except Exception:
        alerts = []
    return jsonify(alerts)


@app.route("/api/alerts/<alert_id>/acknowledge", methods=["POST"])
def api_acknowledge_alert(alert_id):
    """Acknowledge a single alert by ID."""
    db = _get_db()
    try:
        db.acknowledge_alert(alert_id)
        return jsonify({"status": "ok", "alert_id": alert_id})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


# ---------------------------------------------------------------------------
# API: Stats
# ---------------------------------------------------------------------------

@app.route("/api/stats")
def api_stats():
    """Return detection aggregates, occupancy, and active camera count."""
    db = _get_db()
    return jsonify({
        **db.get_stats(),
        "persons_inside": db.get_persons_inside(),
        "active_cameras": len(db.get_cameras()),
    })

# ---------------------------------------------------------------------------
# API: Camera Stats
# ---------------------------------------------------------------------------

@app.route("/api/camera_stats")
def api_camera_stats():
    """Return per-camera violation counts."""
    db = _get_db()
    try:
        stats = db.get_camera_stats()
        return jsonify(stats)
    except Exception:
        pass

    # Fallback: compute from detections
    try:
        detections = db.get_detections(limit=10000)
    except Exception:
        detections = []

    camera_map: dict[str, int] = {}
    for d in (detections or []):
        if not isinstance(d, dict):
            continue
        cam = d.get("camera_id", d.get("camera", "unknown"))
        if d.get("status", "").lower() in ("violation", "non_compliant", "alert"):
            camera_map[cam] = camera_map.get(cam, 0) + 1

    result = [{"camera_id": k, "violations": v} for k, v in camera_map.items()]
    return jsonify(result)


# ---------------------------------------------------------------------------
# API: Person Log
# ---------------------------------------------------------------------------

@app.route("/api/person_log")
def api_person_log():
    """Return person entry/exit log."""
    db = _get_db()
    person_id = request.args.get("person_id")
    limit = request.args.get("limit", 100, type=int)

    try:
        if person_id:
            log = db.get_person_log(person_id=person_id, limit=limit)
        else:
            log = db.get_person_log(limit=limit)
    except TypeError:
        try:
            log = db.get_person_log()
        except Exception:
            log = []
    except Exception:
        log = []

    return jsonify(log)


# ---------------------------------------------------------------------------
# API: Natural Language Query
# ---------------------------------------------------------------------------

@app.route("/api/query", methods=["POST"])
def api_query():
    """
    Accept a JSON body with ``{"question": "..."}`` and return NLQ results.
    """
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("question"), str):
        return jsonify({"error": "A question is required"}), 400
    question = data["question"].strip()
    if not 1 <= len(question) <= 2000:
        return jsonify({"error": "Question must contain 1–2000 characters"}), 400
    mode = data.get("mode", app.config["FACTORY_PROFILE"].get("nlq_mode", "auto"))
    if mode not in ("auto", "regex", "llm"):
        return jsonify({"error": "Query mode must be auto, regex, or llm"}), 400

    nlq = _get_nlq()
    try:
        result = nlq.process_query(question, mode=mode)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

    return jsonify(result)


# ---------------------------------------------------------------------------
# API: Live Feed (SSE)
# ---------------------------------------------------------------------------

@app.route("/api/live_feed")
def api_live_feed():
    """
    Server-Sent Events endpoint.  Each connected client receives new alerts
    as they are broadcast by the background poller thread.
    """

    def event_stream():
        q: queue.Queue = queue.Queue(maxsize=256)
        with _sse_lock:
            _sse_subscribers.append(q)
        try:
            # Send an initial heartbeat so the client knows the connection is live
            yield "event: connected\ndata: {}\n\n"
            while True:
                try:
                    alert = q.get(timeout=15)
                    yield f"data: {json.dumps(alert)}\n\n"
                except queue.Empty:
                    # Send a keep-alive comment to prevent proxy timeouts
                    yield ": heartbeat\n\n"
        finally:
            with _sse_lock:
                if q in _sse_subscribers:
                    _sse_subscribers.remove(q)

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _start_alert_poller()
    app.run(host="0.0.0.0", port=5000, threaded=True)

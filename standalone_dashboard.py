#!/usr/bin/env python3
"""Compatibility launcher for the FactoryCV Flask dashboard."""

import argparse

from dashboard import _start_alert_poller, app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int, nargs="?", default=5000)
    args = parser.parse_args()
    _start_alert_poller()
    app.run(host="0.0.0.0", port=args.port, threaded=True)

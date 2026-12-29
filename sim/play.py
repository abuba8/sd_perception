"""Open the game and drive it yourself: ``python -m sim.play --scenario highway``."""

from __future__ import annotations

import argparse
import time

from sim.bridge import SCENARIOS, _Server, open_window


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="town")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=8765, help="0 picks a free port")
    args = parser.parse_args()

    server = _Server("127.0.0.1", args.port, on_message=lambda header, picture: None)
    url = f"http://127.0.0.1:{server.port}/?manual&scenario={args.scenario}&seed={args.seed}"
    print(f"Driving at {url}\nCtrl+C stops the server.")
    open_window(url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


if __name__ == "__main__":
    main()

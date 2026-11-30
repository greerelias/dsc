import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the spider classifier web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode and auto-reload")
    args = parser.parse_args()

    from .app import create_app

    create_app().run(host=args.host, port=args.port, debug=args.debug)

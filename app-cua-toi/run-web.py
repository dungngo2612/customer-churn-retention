"""Run the local Tabler frontend with the project's existing Python services."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main():
    import uvicorn
    from churn_retention.entrypoints.tabler.app import create_app
    parser = argparse.ArgumentParser(description="Giao diện Tabler cho ứng dụng giữ chân khách hàng")
    parser.add_argument("--port", type=int, default=8507)
    args = parser.parse_args()
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()

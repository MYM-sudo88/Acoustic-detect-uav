from realtime_srp_refactor.app import RealTimeCNNsrpApp
from realtime_srp_refactor.config import RealtimeConfig


def main():
    cfg = RealtimeConfig()
    app = RealTimeCNNsrpApp(cfg)
    app.run()


if __name__ == "__main__":
    main()

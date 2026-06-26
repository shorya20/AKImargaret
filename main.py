from app import APP
from prometheus_client import start_http_server


def main():
    start_http_server(8000)
    app = APP()
    app.run()


if __name__ == "__main__":
    main()

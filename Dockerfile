FROM ubuntu:jammy
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get -yq install python3-pip python3-venv

COPY main.py /app/
COPY requirements.txt /app/
COPY ./app/ /app/app/
COPY ./model/xgb.json /model/

# COPY ./data/history.csv /data/
# ENV MLLP_ADDRESS="host.docker.internal:8440"
# ENV PAGER_ADDRESS="host.docker.internal:8441"

RUN python3 -m venv /app/venv
RUN /app/venv/bin/pip3 install -r /app/requirements.txt
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["/app/venv/bin/python3", "/app/main.py"]
CMD ["--mode=online", "--model=/model/xgb.json", "--history=/data/history.csv", "--database=/data/database.db", "--db_type=sqlite"]

# For coursework 3:
# CMD ["--mode=online", "--model=/model/xgb.json", "--history=/data/history.csv", "--database=/data/database.db", "--db_type=dict"] 
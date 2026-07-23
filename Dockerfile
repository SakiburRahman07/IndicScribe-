FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/indicscribe
COPY . .
RUN python -m pip install ".[report]"

ENTRYPOINT ["indicscribe"]
CMD ["demo", "--output", "/opt/indicscribe/outputs/demo"]


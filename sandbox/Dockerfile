FROM python:3.13.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace

COPY requirements.txt /tmp/sandbox-requirements.txt

RUN python -m pip install \
    --no-cache-dir \
    --no-compile \
    -r /tmp/sandbox-requirements.txt \
    && rm -f /tmp/sandbox-requirements.txt

RUN mkdir -p /opt/nexcode \
    && chmod 755 /opt/nexcode

COPY pytest_reporter.py /opt/nexcode/pytest_reporter.py

RUN chmod 444 /opt/nexcode/pytest_reporter.py

ENV PYTHONPATH=/opt/nexcode

USER 65532:65532

CMD ["python", "--version"]
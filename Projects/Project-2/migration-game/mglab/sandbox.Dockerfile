# Agent image for `python -m mglab ... --sandbox docker` (build: python -m mglab sandbox-build).
# Mirrors the official setup: the course Python version and requirements.txt; the agent's
# folder and the course agent_wrapper.py are mounted read-only at run time.
FROM python:3.14-slim
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt
WORKDIR /submission

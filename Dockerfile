FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY config ./config

ENV AGG_CONFIG_PATH=/srv/config/task.json

EXPOSE 8000

# A single uvicorn worker is intentional: the task's state is in-process
# memory, so multiple workers would each keep independent state.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

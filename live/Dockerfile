# One image for the server and every hospital (the command differs). Build context is this folder only, so no thesis
# data, checkpoints or histories can end up in an image.
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install --no-cache-dir numpy
WORKDIR /app
COPY fl_core.py hospital.py server.py agent_policy.py dashboard.html /app/
EXPOSE 8080
CMD ["python", "server.py"]

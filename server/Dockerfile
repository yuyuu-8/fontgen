FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml ./
COPY fontgen ./fontgen
COPY server ./server
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -e ".[server]"
# data/ и checkpoints/ монтируются томами (в git их нет)
ENV FONTGEN_DATA=/app/data FONTGEN_CKPT=/app/checkpoints
EXPOSE 8000
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]

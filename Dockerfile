FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 tesseract-ocr && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN --mount=type=secret,id=ca,target=/run/secrets/ca if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca; fi; pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu && grep -Ev "^(streamlit|plotly|pytesseract|pandas)$" requirements.txt > /tmp/api.txt && pip install --no-cache-dir -r /tmp/api.txt
COPY src src
COPY backend backend
COPY benchmarks benchmarks
COPY config.yaml .
CMD ["uvicorn","backend.app.main:app","--host","0.0.0.0","--port","8000"]

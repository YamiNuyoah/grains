FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    git build-essential libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY CA/mesca-main/requirements.txt /tmp/mesca_requirements.txt

RUN pip install --no-cache-dir -r /tmp/mesca_requirements.txt || true

RUN pip install --no-cache-dir \
    flask flask-cors requests \
    numpy scipy pandas matplotlib h5py pyyaml tqdm pillow opencv-python-headless

EXPOSE 8003

CMD ["python", "services/ca_service.py"]
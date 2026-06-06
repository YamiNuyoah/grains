FROM python:3.11-slim

WORKDIR /app

COPY requirements_docker.txt /tmp/requirements_docker.txt

RUN pip install --no-cache-dir -r /tmp/requirements_docker.txt

RUN pip install --no-cache-dir \
    flask flask-cors gunicorn requests psycopg2-binary sqlalchemy \
    numpy scipy pandas matplotlib h5py pyyaml tqdm pillow \
    opencv-python-headless pytesseract

EXPOSE 5000 5173

CMD ["python", "server.py"]
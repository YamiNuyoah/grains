FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    git build-essential libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip

# 先装普通 Python 包，走默认 PyPI
RUN pip install --no-cache-dir \
    flask flask-cors requests \
    numpy scipy pandas matplotlib pillow opencv-python-headless \
    scikit-image scikit-learn h5py PyYAML tqdm psutil

# 再单独装 PyTorch CPU 版
RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

EXPOSE 8001

CMD ["python", "services/dmr_service.py"]
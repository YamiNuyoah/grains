FROM damaskmultiphysics/jupyter-damask:latest AS damask_py

FROM damaskmultiphysics/damask-grid:latest

USER root

WORKDIR /app

RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --break-system-packages --no-cache-dir \
    flask flask-cors requests \
    numpy scipy pandas matplotlib h5py pyyaml scikit-image pillow opencv-python-headless vtk

COPY --from=damask_py /usr/local/lib/python3.13/site-packages/damask /opt/damask_py/damask

ENV PYTHONPATH=/opt/damask_py
ENV DAMASK_GRID_EXE=/usr/bin/DAMASK_grid
ENV DAMASK_SERVICE_PYTHON_EXE=python3
ENV PUBLIC_BASE_URL=http://127.0.0.1:5000

EXPOSE 8002

CMD ["python3", "services/damask_service.py"]
# Sidecar Docker Image
# For BRD Prediction Federated Learning
#
# Build:
#   docker build -t fl-sidecar .
#
# Run sidecar for a specific lab (all config via env vars):
#   docker run -e LAB_ID=1 -e POD_URL=http://... fl-sidecar
#
# Run any other script (ENTRYPOINT stays as python):
#   docker run fl-sidecar feature_builder.py --lab 1
#   docker run fl-sidecar graph_builder.py
#   docker run fl-sidecar run_fl_simulation.py --local

FROM python:3.11-slim

# Unbuffered stdout so print() lines (epoch progress, feature builder steps)
# appear live and in order in docker logs, interleaved correctly with logging.
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# System dependencies required by torch-geometric and rdflib
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY fl_sidecar.py .
COPY solid_auth.py .
COPY evaluate_fl.py .
COPY fl_client.py .
COPY feature_builder.py .
COPY graph_builder.py .
COPY model.py .
COPY fl_config.py .
COPY fl_server.py .
COPY run_fl_simulation.py .

# Pre-create output directories
RUN mkdir -p /app/fl_outputs/global

# Default configuration - LAB_ID drives the default POD_URL and OUTPUT_DIR
# when those are not set explicitly. Override all of these via -e or
# docker-compose environment: to deploy for a specific lab.
ENV LAB_ID=1
ENV POD_URL=http://localhost:3001/RDFoutputCattleSampleLab1.ttl
ENV ONTOLOGY_URL=http://localhost:3001/ontology/LiveStockHealthOntology.rdf
ENV FL_SERVER_URL=https://your-azure-function.azurewebsites.net/api/fl_server

# Run the sidecar as the default command.
# ENTRYPOINT stays as python so other scripts can still be run directly.
ENTRYPOINT ["python"]
CMD ["fl_sidecar.py"]

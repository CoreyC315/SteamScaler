# 1. Use a consistent Python base image
FROM python:3.9-slim-bullseye

# 2. Install Java for PySpark and other system utilities
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        openjdk-11-jre-headless \
        procps \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# 3. Set the application's working directory
WORKDIR /app

# 4. Copy and install the Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the main API script into the container
COPY inference-api.py .

# 6. Expose port 8000 so the container can receive traffic
EXPOSE 8000

# 7. Define the command to start the Uvicorn web server
#    - "inference-api:app": Tells Uvicorn to run the 'app' object from the 'inference-api.py' file.
#    - "--host 0.0.0.0": Makes the server accessible from outside the container.
#    - "--port 8000": Runs the server on the port we exposed.
CMD ["uvicorn", "inference-api:app", "--host", "0.0.0.0", "--port", "8000"]
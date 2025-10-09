# Use the same Python base image
FROM python:3.9-slim-bullseye

# 1. Install Java, which is required by Spark, and unzip for your script
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        openjdk-11-jre-headless \
        unzip \
        procps \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# 2. Set the working directory
WORKDIR /app

# 3. Copy and install Python dependencies (including pyspark)
# This leverages Docker's layer caching effectively.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy the application script
COPY ingest.py .
COPY verify.py .

# 5. Define the command to run your script
CMD ["python", "ingest.py"]
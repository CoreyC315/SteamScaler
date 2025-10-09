# 1. Use the same Python base image for consistency
FROM python:3.9-slim-bullseye

# 2. Install dependencies
# - openjdk-11-jre-headless: Required by PySpark to run on the JVM.
# - procps: Includes the 'ps' command, which Spark's scripts use.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        openjdk-11-jre-headless \
        procps \
    && apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# 3. Set the working directory
WORKDIR /app

# 4. Copy and install Python dependencies
# This step is cached by Docker and only re-runs if requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the application script
COPY train.py .

# 6. Define the command to run when the container starts
CMD ["python", "train.py"]
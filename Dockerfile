# Use the exact base image suggested in the project description
FROM python:3.9-slim-buster

# Set the working directory
WORKDIR /app

# Install dependencies strictly and cleanly
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy only the necessary directories
COPY src/ ./src/
COPY tests/ ./tests/

# Ensure Python can find the src module
ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1

# Expose the API port
EXPOSE 8000

# Start the FastAPI application
CMD ["uvicorn", "src.inference_api:app", "--host", "0.0.0.0", "--port", "8000"]
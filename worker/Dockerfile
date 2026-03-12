FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for unstructured processing and pdfs
RUN apt-get update && apt-get install -y \
    libpoppler-cpp-dev \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .

RUN mkdir -p /app/docs

CMD ["python", "main.py"]

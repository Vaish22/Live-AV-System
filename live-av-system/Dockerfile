FROM python:3.10-slim

# Install system dependencies including VLC and audio processing tools
RUN apt-get update && apt-get install -y \
    vlc \
    libsndfile1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
CMD ["python", "main.py"]

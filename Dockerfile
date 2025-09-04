FROM python:3.11.9-slim-bullseye

# Prevent interactive prompts
ENV DEBIAN_FRONTEND=noninteractive

# Set paths for model caches
ENV TRANSFORMERS_CACHE=/root/.cache/huggingface/transformers
ENV HF_HOME=/root/.cache/huggingface
ENV NLTK_DATA=/usr/local/nltk_data
ENV SPACY_CACHE=/root/.cache/spacy

# Set working directory
WORKDIR /app

# Install required OS packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    poppler-utils \
    libmagic-dev \
    python3-dev \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# --- PRELOAD NEEDED MODELS FOR OFFLINE USE ---

# Download NLTK corpora
RUN python -m nltk.downloader punkt stopwords wordnet -d $NLTK_DATA

# Download SpaCy model
RUN python -m spacy download en_core_web_sm

# Preload Hugging Face Transformers model (e.g., BERT)
RUN python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('bert-base-uncased'); AutoModel.from_pretrained('bert-base-uncased')"


# Preload SentenceTransformer model
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"


# Copy app code
COPY . .

# Entrypoint for CLI or app
ENTRYPOINT ["python", "app_cli.py"]

# Spark-TTS Khmer — Multi-Model Docker Deployment

Chat-style web UI + FastAPI server for testing and comparing multiple fine-tuned Spark-TTS Khmer models directly from Hugging Face inside Docker.

- Shares one `BiCodec` (~626 MB) and lazily swaps LLMs on demand so peak VRAM stays **~2.7 GB** (fits comfortably on a 6 GB GPU or runs on CPU).
- Auto-segments unspaced Khmer text with `khmer-nltk`.

## Configure Your Two Models

Edit `MODELS_JSON` in `docker-compose.yml` to point to your two Hugging Face repos:

```yaml
- |
  MODELS_JSON=[
    {
      "id": "v1",
      "label": "Spark-TTS Khmer v1 (Original)",
      "repo_id": "InnocentKheang/spark-tts-khmer",
      "default_speaker": "",
      "description": "Original full fine-tune"
    },
    {
      "id": "v2",
      "label": "Spark-TTS Khmer v2 (Tuned)",
      "repo_id": "InnocentKheang/spark-tts-khmer-v2",
      "default_speaker": "",
      "description": "v2 fine-tune with khmer-nltk & cosine LR"
    }
  ]
```

> If either Hugging Face repo is private, also add `- HF_TOKEN=hf_...` under `environment:`.

## Run with Docker

```bash
cd spark-tts-deploy

# With NVIDIA GPU (Recommended — ~2.7 GB VRAM):
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build

# Or CPU only:
docker compose up --build
```

Open **http://localhost:8000**, pick a model from the dropdown, and send the same Khmer sentence to each model to compare the audio outputs directly in the chat feed.

## API Usage (Optional)

```bash
curl -X POST http://localhost:8000/api/tts \
  -H "Content-Type: application/json" \
  -d '{"text": "សួស្តីតើអ្នកសុខសប្បាយជាទេ?", "model_id": "v1", "temperature": 0.55}' \
  --output speech.wav
```

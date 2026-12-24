# App and deployment (member 4)

Planned layers, built in this order. Stop when time runs out:

1. `backend/`: FastAPI service. Loads a checkpoint through `src.models.load_checkpoint`, exposes `POST /predict` (image in, class, confidence and Grad-CAM out), logs each check to SQLite.
2. `bot/`: Telegram bot sending alerts with the Grad-CAM image. Commands: `/status`, `/history`, `/check_now`. Alert only when confidence is above a threshold in 2-3 consecutive captures.
3. `camera/`: snapshot fetcher (phone running IP Webcam, or a folder replayed on a schedule) calling the backend every N hours during daylight.
4. `dashboard/`: Streamlit or Gradio page with the status history and a robustness playground.

Rules:

- Inference runs on the server, never on the phone.
- Use `src/gradcam.py`, do not reimplement it.
- Put secrets (bot token, API key) in environment variables, never in git.

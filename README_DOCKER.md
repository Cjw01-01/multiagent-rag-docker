# Dockerizing the Multi-Agent RAG Supervisor

Two methods to run the multi-agent system in Docker containers.

## Project structure

```
docker/
├── backend/
│   ├── Dockerfile          # Backend image definition
│   ├── requirements.txt    # Python deps (FastAPI, LangGraph, Gemini, etc.)
│   └── app.py              # Full multi-agent system as a FastAPI server
├── frontend/
│   ├── Dockerfile          # Frontend image definition
│   ├── requirements.txt    # Python deps (Streamlit, requests)
│   └── app.py              # Chat UI that calls the backend
├── docker-compose.yml      # Method 2: Compose orchestration
├── .env                    # Put your GOOGLE_API_KEY here
└── README_DOCKER.md        # This file
```

## Prerequisites

1. Docker installed (`docker --version`)
2. A valid `GOOGLE_API_KEY` (Gemini API key)

---

## Method 1: Dockerfile, Image, Container, Network (manual commands)

### Step 1 — Create a Docker network

```bash
docker network create multiagent-net
```

### Step 2 — Build the images

```bash
docker build -t multiagent-backend  ./backend
docker build -t multiagent-frontend ./frontend
```

### Step 3 — Run the backend container

```bash
docker run -d \
  --name backend \
  --network multiagent-net \
  -p 8000:8000 \
  -e GOOGLE_API_KEY=your-key-here \
  multiagent-backend
```

### Step 4 — Run the frontend container

```bash
docker run -d \
  --name frontend \
  --network multiagent-net \
  -p 8501:8501 \
  -e BACKEND_URL=http://backend:8000 \
  multiagent-frontend
```

### Step 5 — Use the app

- Frontend (Streamlit): http://localhost:8501
- Backend API directly: http://localhost:8000/docs

### Step 6 — Inspect / debug

```bash
docker ps                          # List running containers
docker logs backend                # Backend logs
docker logs frontend               # Frontend logs
docker exec -it backend bash       # Shell into backend container
docker network inspect multiagent-net  # See connected containers
```

### Step 7 — Stop and clean up

```bash
docker stop backend frontend
docker rm backend frontend
docker network rm multiagent-net
```

---

## Method 2: Docker Compose

### Step 1 — Set your API key

Edit `.env` in this folder:

```
GOOGLE_API_KEY=your-actual-key
```

### Step 2 — Build and start

```bash
docker compose up --build
```

This builds both images, creates the `multiagent-net` bridge network, and starts both containers.

### Step 3 — Use the app

- Frontend: http://localhost:8501
- Backend: http://localhost:8000/docs

### Step 4 — Stop

```bash
docker compose down
```

---

## How it works

| Component | Container | Port | Role |
|-----------|-----------|------|------|
| Backend   | `multiagent-backend`  | 8000 | FastAPI server running the full LangGraph multi-agent (supervisor, research, math, DB, writer agents) with RAG over the Israel–Gaza document |
| Frontend  | `multiagent-frontend` | 8501 | Streamlit chat UI that sends user messages to the backend via HTTP over the Docker network |

The two containers communicate over the `multiagent-net` bridge network. The frontend resolves the backend by its container/service name (`backend`), which Docker DNS handles automatically.

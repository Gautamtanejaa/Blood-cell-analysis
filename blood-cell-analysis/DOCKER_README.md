# Docker Deployment Guide

## Quick Start

### 1. Setup Environment Variables

```bash
cp .env.example .env
# Edit .env and set your GEMINI_API_KEY and other variables
```

### 2. Run with Docker Compose

**CPU-only deployment:**
```bash
docker-compose --profile cpu up -d
```

**GPU-enabled deployment:**
```bash
docker-compose --profile gpu up -d
```

### 3. Access the Application

- **Frontend:** http://localhost
- **Backend API:** http://localhost:8000
- **API Docs:** http://localhost:8000/docs
- **PostgreSQL:** localhost:5432

---

## Services

### Backend (FastAPI)
- **Image:** Custom multi-stage build
- **Port:** 8000
- **Profiles:** `cpu` or `gpu`
- **Health Check:** `GET /health/`
- **Workers:** 4 (CPU) / 2 (GPU)

### Frontend (React + Nginx)
- **Image:** Custom multi-stage build (Node → Nginx)
- **Port:** 80
- **Static Assets:** Cached for 1 year
- **SPA Routing:** All routes serve `index.html`

### PostgreSQL
- **Image:** `postgres:15-alpine`
- **Port:** 5432
- **Volume:** `postgres_data` (persistent)
- **Health Check:** `pg_isready`

---

## Build Arguments

### Backend
- `PYTHON_VERSION` (default: 3.10)
- `CUDA_VERSION` (default: 11.8.0)

### Frontend
- `NODE_VERSION` (default: 18)
- `VITE_API_URL` (default: http://localhost:8000)

---

## Volume Mounts

### Backend
```yaml
volumes:
  - ./experiments:/app/experiments:ro          # Model checkpoints (read-only)
  - ./backend/uploads:/app/backend/uploads     # Uploaded images
  - ./backend/logs:/app/backend/logs           # Application logs
  - ./data:/app/data:ro                        # Training data (read-only)
```

### PostgreSQL
```yaml
volumes:
  - postgres_data:/var/lib/postgresql/data     # Persistent database
```

---

## GPU Support

### Prerequisites
1. **NVIDIA GPU** with CUDA support
2. **NVIDIA Docker Runtime** installed:
   ```bash
   # Install nvidia-docker2
   distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
   curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
   curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
     sudo tee /etc/apt/sources.list.d/nvidia-docker.list
   sudo apt-get update && sudo apt-get install -y nvidia-docker2
   sudo systemctl restart docker
   ```

3. **Verify GPU access:**
   ```bash
   docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
   ```

### Run with GPU
```bash
docker-compose --profile gpu up -d
```

---

## Development Mode

### 1. Create override file
```bash
cp docker-compose.override.yml.example docker-compose.override.yml
```

### 2. Start with hot-reload
```bash
docker-compose --profile cpu up
```

Changes to Python/React code will auto-reload.

---

## Commands

### Build images
```bash
docker-compose build
```

### Start services
```bash
docker-compose --profile cpu up -d
```

### Stop services
```bash
docker-compose down
```

### View logs
```bash
docker-compose logs -f backend
docker-compose logs -f frontend
docker-compose logs -f postgres
```

### Restart a service
```bash
docker-compose restart backend
```

### Execute commands in container
```bash
docker-compose exec backend python -m scripts.train_yolo
docker-compose exec postgres psql -U bloodcell -d bloodcell_db
```

### Remove all (including volumes)
```bash
docker-compose down -v
```

---

## Database Migrations

### Initialize database tables
```bash
docker-compose exec backend python -c "from database import init_db; init_db()"
```

### Backup database
```bash
docker-compose exec postgres pg_dump -U bloodcell bloodcell_db > backup.sql
```

### Restore database
```bash
cat backup.sql | docker-compose exec -T postgres psql -U bloodcell bloodcell_db
```

---

## Production Deployment

### 1. Update `.env` for production
```env
DEBUG=False
POSTGRES_PASSWORD=<strong_password>
GEMINI_API_KEY=<your_production_key>
CORS_ORIGINS=["https://yourdomain.com"]
```

### 2. Use production compose file
```bash
docker-compose -f docker-compose.yml --profile cpu up -d
```

### 3. Enable HTTPS (recommended)
Add a reverse proxy (Nginx/Traefik) with SSL certificates.

Example Nginx config:
```nginx
server {
    listen 443 ssl http2;
    server_name yourdomain.com;

    ssl_certificate /path/to/cert.pem;
    ssl_certificate_key /path/to/key.pem;

    location / {
        proxy_pass http://localhost:80;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }

    location /api/ {
        proxy_pass http://localhost:8000/;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

---

## Troubleshooting

### Backend won't start
```bash
# Check logs
docker-compose logs backend

# Common issues:
# - Missing GEMINI_API_KEY
# - Model checkpoint not found
# - Database connection failed
```

### Frontend shows 502 Bad Gateway
```bash
# Ensure backend is healthy
docker-compose ps
curl http://localhost:8000/health/

# Check backend logs
docker-compose logs backend
```

### GPU not detected
```bash
# Verify nvidia-docker runtime
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi

# Check docker-compose GPU config
docker-compose config
```

### Database connection refused
```bash
# Wait for postgres to be ready
docker-compose logs postgres

# Check health status
docker-compose ps postgres
```

---

## Resource Limits

Add resource constraints in `docker-compose.yml`:

```yaml
services:
  backend:
    deploy:
      resources:
        limits:
          cpus: '4'
          memory: 8G
        reservations:
          cpus: '2'
          memory: 4G
```

---

## Security Checklist

- [ ] Change default PostgreSQL password
- [ ] Set strong `GEMINI_API_KEY`
- [ ] Disable `DEBUG` in production
- [ ] Restrict `CORS_ORIGINS` to your domain
- [ ] Use HTTPS with valid SSL certificates
- [ ] Run containers as non-root user (already configured)
- [ ] Keep Docker images updated
- [ ] Enable firewall rules
- [ ] Regular database backups
- [ ] Monitor logs for suspicious activity

---

## Monitoring

### Health checks
```bash
# Backend
curl http://localhost:8000/health/

# Frontend
curl http://localhost/health

# Database
docker-compose exec postgres pg_isready -U bloodcell
```

### Resource usage
```bash
docker stats
```

### Container inspection
```bash
docker-compose exec backend env
docker-compose exec backend ps aux
```

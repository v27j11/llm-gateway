# 🚀 LLM Inference Gateway with Semantic Caching

A high-performance FastAPI-based LLM inference gateway with **semantic caching**, **Redis integration**, and **real-time monitoring** via Prometheus & Grafana.

![Status](https://img.shields.io/badge/status-production-brightgreen)
![Python](https://img.shields.io/badge/python-3.11-blue)
![FastAPI](https://img.shields.io/badge/fastapi-0.104.1-green)
![License](https://img.shields.io/badge/license-MIT-blue)

## ✨ Features

### 🎯 Core Functionality
- **LLM Inference**: Integration with HuggingFace models (Meta Llama 3 8B Instruct by default)
- **Semantic Caching**: Smart response caching using cosine similarity on embeddings
- **Fast Responses**: Cached responses return in <1 second vs 30+ seconds for LLM calls
- **Embeddings**: Built-in sentence embedding generation using all-MiniLM-L6-v2

### 📊 Monitoring & Observability
- **Prometheus Integration**: Automatic metrics export for monitoring
- **Grafana Dashboards**: Real-time visualization of gateway performance
- **Health Checks**: Built-in health endpoints for all services
- **Request Tracking**: Request IDs for distributed tracing

### 🔧 Production Ready
- **Rate Limiting**: Configurable requests per minute limit
- **Error Handling**: Specific exception handlers with proper HTTP status codes
- **Input Validation**: Pydantic models for request validation
- **Logging**: Structured logging with configurable levels

### 🛡️ Reliability
- **Redis Integration**: Persistent caching with TTL support
- **Connection Pooling**: Stable database connections
- **Graceful Degradation**: System works even if cache unavailable
- **Docker Compose**: Complete containerized deployment

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Client Requests                      │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
        ┌────────────────────────────────┐
        │      FastAPI Gateway (8000)    │
        │   - Request validation         │
        │   - Rate limiting              │
        │   - Metrics export             │
        └────────────────────────────────┘
                    │         │
         ┌──────────┘         └──────────┐
         ▼                                ▼
    ┌─────────────┐            ┌─────────────────┐
    │  Redis      │            │  HuggingFace    │
    │  Cache      │            │  LLM API        │
    │  (6379)     │            │                 │
    └─────────────┘            └─────────────────┘
         │
         └──────────────────────┐
                                ▼
                    ┌──────────────────────┐
                    │   Prometheus (9090)  │
                    │   - Metrics storage  │
                    │   - Time-series DB   │
                    └──────────────────────┘
                                │
                                ▼
                    ┌──────────────────────┐
                    │   Grafana (3000)     │
                    │   - Dashboards       │
                    │   - Visualizations   │
                    └──────────────────────┘
```

---

## 📋 Quick Start

### Prerequisites
- Docker & Docker Compose
- HuggingFace API key (get one at https://huggingface.co/settings/tokens)
- 4GB RAM minimum
- 2GB disk space

### Installation

1. **Clone the repository**
```bash
git clone <repository-url>
cd llm-gateway
```

2. **Create environment file**
```bash
cp .env.example .env
```

3. **Add your HuggingFace API key**
```bash
nano .env
# Set: HF_API_KEY=hf_your_actual_token_here
```

4. **Start all services**
```bash
docker-compose up -d
```

5. **Verify deployment**
```bash
# Check all services are running
docker-compose ps

# Test the gateway
curl http://localhost:8000/health
```

---

## 🔌 API Endpoints

### Health Check
```bash
GET /health
```

**Response:**
```json
{
  "status": "ok",
  "version": "1.0.0",
  "timestamp": "2026-03-10T12:00:00.000000",
  "cache_stats": {
    "status": "ok",
    "cached_entries": 42,
    "similarity_threshold": 0.75,
    "cache_ttl_seconds": 3600
  }
}
```

### Query LLM
```bash
POST /query
Content-Type: application/json

{
  "prompt": "What is machine learning?"
}
```

**Response:**
```json
{
  "source": "cache",
  "response": "Machine learning is a subset of artificial intelligence...",
  "timestamp": "2026-03-10T12:00:05.123456",
  "processing_time_ms": 145.23
}
```

**Response Fields:**
- `source`: "cache" (fast, <1s) or "llm" (slower, 30+s)
- `response`: The LLM's answer
- `timestamp`: When the response was generated
- `processing_time_ms`: How long it took

### Get Statistics
```bash
GET /stats
```

### Clear Cache
```bash
POST /cache/clear
```

### Prometheus Metrics
```bash
GET /metrics
```

---

## 📊 Monitoring

### Services Access
- **Gateway API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000 (admin/admin)

### Available Metrics

| Metric | Type | Description |
|--------|------|-------------|
| `http_requests_total` | Counter | Total HTTP requests |
| `cache_hits_total` | Counter | Successful cache hits |
| `cache_misses_total` | Counter | Cache misses (LLM calls) |
| `request_duration_seconds` | Histogram | Request response time |
| `llm_response_time_seconds` | Histogram | LLM processing time |
| `active_requests` | Gauge | Currently active requests |

### Prometheus Query Examples

```promql
# Total requests
http_requests_total

# Cache hit rate (%)
100 * cache_hits_total / (cache_hits_total + cache_misses_total)

# Average response time
rate(request_duration_seconds_sum[5m]) / rate(request_duration_seconds_count[5m])

# Requests per minute
rate(http_requests_total[1m])
```

### Creating Grafana Dashboards

1. Open http://localhost:3000
2. Login: admin/admin
3. Click **+** → **Dashboard**
4. Click **Add new panel**
5. Select **Prometheus** data source
6. Enter metric query (e.g., `http_requests_total`)
7. Choose visualization type
8. Click **Apply** → **Save**

---

## 🔧 Configuration

Edit `.env` file:

```env
# LLM Configuration
HF_API_KEY=hf_your_token              # HuggingFace API key (required)
HF_MODEL=meta-llama/Meta-Llama-3-8B-Instruct
LLM_TEMPERATURE=0.2                   # 0-1: Lower = more deterministic
LLM_MAX_TOKENS=150                    # Maximum response length
LLM_REQUEST_TIMEOUT=30                # Seconds before timeout

# Redis Cache
REDIS_HOST=redis                      # Docker service name (don't change)
REDIS_PORT=6379
CACHE_TTL=3600                        # Cache expiration in seconds
SIMILARITY_THRESHOLD=0.75             # For semantic matching (0-1)

# Rate Limiting
MAX_REQUESTS_PER_MINUTE=60            # Requests per minute limit
MAX_PROMPT_LENGTH=5000                # Maximum prompt characters

# Logging
LOG_LEVEL=INFO                        # DEBUG, INFO, WARNING, ERROR
```

---

## 📁 Project Structure

```
llm-gateway/
├── main.py                 # FastAPI application
├── Dockerfile              # Container configuration
├── docker-compose.yml      # Multi-container setup
├── requirements.txt        # Python dependencies
├── prometheus.yml          # Prometheus config
├── .env                    # Environment variables
├── .env.example           # Example env file
└── app/
    ├── __init__.py        # Package init
    ├── cache.py           # Redis caching
    ├── embeddings.py      # Embeddings
    └── llm_client.py      # LLM integration
```

---

## 🚀 Usage Examples

### Example 1: Make a Query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is Python?"}'
```

### Example 2: Test Caching
```bash
# First query - calls LLM (~30 seconds)
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is Python?"}'

# Second identical query - from cache (~1 second)
sleep 3
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is Python?"}'
```

### Example 3: Check Health
```bash
curl http://localhost:8000/health | jq .
```

### Example 4: View Metrics
```bash
curl http://localhost:8000/metrics | head -20
```

---

## 🐛 Troubleshooting

### Services Won't Start
```bash
# Check status
docker-compose ps

# View logs
docker-compose logs gateway
docker-compose logs redis
docker-compose logs prometheus

# Rebuild
docker-compose down -v
docker-compose build --no-cache
docker-compose up -d
```

### Cache Not Working
```bash
# Test Redis
docker-compose exec redis redis-cli ping
# Expected output: PONG

# Check cached entries
docker-compose exec redis redis-cli keys "cache:*"

# Clear cache
curl -X POST http://localhost:8000/cache/clear
```

### Prometheus Not Scraping
1. Go to http://localhost:9090
2. Click **Status** → **Targets**
3. Check `gateway:8000` status
4. If DOWN, verify `prometheus.yml`

### Grafana Metrics Empty
1. Make queries to the gateway first
2. Wait 15 seconds (Prometheus scrape interval)
3. Refresh Grafana
4. Verify Prometheus data source connection

---

## 📈 Performance

### Typical Response Times
- **Cache Hit**: 500ms - 1s
- **Cache Miss (LLM)**: 30-40 seconds
- **Average (80% hit rate)**: ~8 seconds

### Cache Behavior
- **Hit Rate**: 60-90% (depends on query diversity)
- **Memory**: ~500MB - 2GB (configurable)
- **Auto-Expiration**: Based on CACHE_TTL setting

---

## 🔐 Security

1. **API Keys**: Store HF_API_KEY in .env (never commit to git)
2. **Rate Limiting**: Default 60 req/min (adjust as needed)
3. **Input Validation**: Max 5000 character prompts
4. **Production**: Use reverse proxy with HTTPS

---

## 📚 Dependencies

**Core:**
- FastAPI 0.104.1+
- Uvicorn 0.24.0+
- Pydantic 2.5.0+
- Requests 2.31.0+

**ML/NLP:**
- sentence-transformers 2.2.2+
- numpy 1.24.3+

**Caching:**
- redis 5.0.1+

**Monitoring:**
- prometheus-client 0.19.0+

---

## 🧪 Testing

```bash
# Unit tests
pytest tests/ -v

# Check health
curl http://localhost:8000/health

# Make test queries
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"prompt": "test"}'
```

---

## 📝 Environment Variables

| Variable | Default | Required | Description |
|----------|---------|----------|-------------|
| `HF_API_KEY` | None | ✅ | HuggingFace token |
| `REDIS_HOST` | redis | No | Redis hostname |
| `REDIS_PORT` | 6379 | No | Redis port |
| `CACHE_TTL` | 3600 | No | Cache TTL (seconds) |
| `SIMILARITY_THRESHOLD` | 0.75 | No | Similarity cutoff |
| `LLM_TEMPERATURE` | 0.2 | No | Response randomness |
| `LLM_MAX_TOKENS` | 150 | No | Max response length |
| `MAX_REQUESTS_PER_MINUTE` | 60 | No | Rate limit |
| `MAX_PROMPT_LENGTH` | 5000 | No | Max prompt length |
| `LOG_LEVEL` | INFO | No | Logging level |

---

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/amazing`
3. Commit: `git commit -m 'Add feature'`
4. Push: `git push origin feature/amazing`
5. Open Pull Request

---

## 📄 License

MIT License - see LICENSE file for details.

---

## 🆘 Support

### Documentation
- API Docs: http://localhost:8000/docs
- GitHub Issues: Create an issue with error details

### Getting Help
- Check Troubleshooting section
- Review Docker logs: `docker-compose logs -f`
- Check Prometheus: http://localhost:9090
- Check Grafana: http://localhost:3000

---

## 🗺️ Roadmap

- [ ] Multi-model support
- [ ] Authentication (API keys)
- [ ] Batch processing
- [ ] Streaming responses
- [ ] Advanced caching strategies
- [ ] Distributed tracing
- [ ] Custom metrics
- [ ] Alert rules
- [ ] Database logging
- [ ] Load balancing

---

## 📊 Project Status

| Component | Status |
|-----------|--------|
| Gateway API | ✅ Ready |
| Redis Cache | ✅ Stable |
| Prometheus | ✅ Working |
| Grafana | ✅ Ready |
| Documentation | ✅ Complete |

---

**Made with ❤️**

Last Updated: March 10, 2026

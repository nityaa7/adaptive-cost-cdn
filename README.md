# AdaptiveCost CDN — Enterprise Multi-Objective & ML Delivery Network

**Developed by Nitya Agarwal**

AdaptiveCost CDN is a high-performance, cost-aware, self-learning Content Delivery Network (CDN) control plane and HTTP reverse proxy engine.

---

## 🚀 Key Features

1. **Multi-Objective Adaptive Router**: Balances Latency, CPU/Bandwidth Load, Infrastructure Transfer Costs ($/GB), and Cache Hit Prediction.
2. **Contextual Reinforcement Learning Router (LinUCB Bandit)**: Dynamically learns optimal routing weights ($w_{lat}, w_{cost}, w_{load}, w_{cache}$) based on real-time reward signals.
3. **Machine Learning Demand Predictor**: Scikit-Learn `HistGradientBoostingRegressor` with sine/cosine trigonometric cyclical time features for predicting content demand spikes.
4. **Real HTTP Proxy & File Storage**: Serves actual byte streams from local edge disk caches (`storage/edge_mumbai/`, `storage/edge_delhi/`, `storage/edge_bangalore/`).
5. **HMAC-SHA256 Signed URLs & Token Bucket Rate Limiting**: Cryptographic URL signing to block hotlinking and token bucket rate limiting for DDoS protection.
6. **Enterprise Control Center**: Dark mode dashboard featuring real Leaflet.js interactive dark world maps and real-time telemetry analytics.

---

## 🛠️ Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/nityaa7/adaptive-cost-cdn.git
cd adaptive-cost-cdn
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Unit Tests
```bash
python -m unittest discover tests
```

### 4. Start the Web Server & Control Center
```bash
python app.py
```
Open **http://127.0.0.1:8000** in your web browser.

---

## 📁 Project Structure

```
adaptive-cost-cdn/
├── app.py                   # FastAPI Web Server & API Endpoints
├── requirements.txt         # Project Dependencies
├── LICENSE                  # MIT License (Nitya Agarwal)
├── README.md                # Documentation & Setup Guide
├── cdn/                     # Core CDN Models, Router, Simulator, & Security
│   ├── models.py
│   ├── router.py
│   ├── learning.py
│   ├── simulator.py
│   └── security.py
├── ml/                      # Machine Learning & RL Bandit Package
│   ├── dataset.py
│   ├── model.py
│   ├── trainer.py
│   └── bandit_router.py
├── real_server/             # Real HTTP Origin & Edge Proxy Engine
│   ├── origin.py
│   └── edge.py
├── templates/               # Dashboard Web UI (Tailwind, Chart.js, Leaflet.js)
│   └── index.html
└── tests/                   # Automated Unit Test Suite
    ├── test_cdn.py
    ├── test_ml_and_real_server.py
    └── test_advanced_features.py
```

---

## 👤 Author

**Nitya Agarwal**  
GitHub: [@nityaa7](https://github.com/nityaa7)

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.

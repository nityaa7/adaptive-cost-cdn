import os
import time
import numpy as np
from typing import Optional, Dict
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from cdn.models import ClientRequest
from cdn.simulator import CDNSimulator
from cdn.security import HMACURLSigner, TokenBucketRateLimiter
from ml.trainer import MLTrainer
from ml.bandit_router import LinUCBBanditAgent
from real_server.origin import RealOriginStorage
from real_server.edge import RealEdgeNodeProxy

app = FastAPI(title="AdaptiveCost CDN Enterprise ML Engine", version="3.0.0")

# Global Instances
simulator = CDNSimulator()
ml_trainer = MLTrainer()
url_signer = HMACURLSigner()
rate_limiter = TokenBucketRateLimiter(rate_limit_per_min=120, bucket_capacity=20)

bandit_agent = LinUCBBanditAgent(
    arm_ids=[e.id for e in simulator.edges],
    feature_dim=4,
    alpha=0.6
)

real_origin = RealOriginStorage()
real_edges = {
    "edge_mumbai": RealEdgeNodeProxy("mumbai", real_origin),
    "edge_delhi": RealEdgeNodeProxy("delhi", real_origin),
    "edge_bangalore": RealEdgeNodeProxy("bangalore", real_origin)
}

class SingleRequestPayload(BaseModel):
    user_region: str
    content_id: str
    strategy: Optional[str] = "adaptive"

class SignURLPayload(BaseModel):
    content_id: str
    client_ip: str = "127.0.0.1"
    ttl_seconds: int = 300

class BatchSimPayload(BaseModel):
    num_requests: int = 50
    strategy: str = "adaptive"

class BenchmarkPayload(BaseModel):
    num_requests: int = 100

@app.get("/", response_class=HTMLResponse)
def get_dashboard():
    html_file = os.path.join(os.path.dirname(__file__), "templates", "index.html")
    if os.path.exists(html_file):
        with open(html_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h2>AdaptiveCost CDN Web Dashboard template missing.</h2>")

@app.get("/api/network")
def get_network_state():
    edges_data = []
    for edge in simulator.edges:
        real_proxy = real_edges.get(edge.id)
        cached_disk_files = []
        if real_proxy and os.path.exists(real_proxy.storage_dir):
            cached_disk_files = os.listdir(real_proxy.storage_dir)

        edges_data.append({
            "id": edge.id,
            "name": edge.name,
            "location": edge.location,
            "capacity_mb": edge.capacity_mb,
            "used_capacity_mb": round(edge.used_capacity_mb, 2),
            "free_capacity_mb": round(edge.free_capacity_mb, 2),
            "bandwidth_cost_per_gb": edge.bandwidth_cost_per_gb,
            "current_load": round(edge.current_load, 2),
            "cache_count": len(edge.cache),
            "disk_files": cached_disk_files,
            "cached_items": [
                {
                    "content_id": entry.content_id,
                    "content_name": simulator.origin.storage[entry.content_id].name if entry.content_id in simulator.origin.storage else entry.content_id,
                    "size_mb": entry.size_mb,
                    "access_count": entry.access_count,
                    "cached_at": entry.cached_at
                }
                for entry in edge.cache.values()
            ],
            "latencies": edge.latencies
        })

    catalog_data = [
        {
            "id": c.id,
            "name": c.name,
            "size_mb": c.size_mb,
            "category": c.category,
            "popularity_score": simulator.learning_engine.popularity_scores.get(c.id, 0.0)
        }
        for c in simulator.catalog
    ]

    popular_items = simulator.learning_engine.get_popular_content(limit=5)
    prefetch_logs = [
        {
            "timestamp": round(log.timestamp, 2),
            "content_name": log.content_name,
            "target_edge_name": log.target_edge_name,
            "popularity_score": round(log.popularity_score, 3),
            "reason": log.reason,
            "cost_usd": log.cost_usd
        }
        for log in reversed(simulator.learning_engine.prefetch_history[-10:])
    ]

    return {
        "origin": {
            "id": simulator.origin.id,
            "name": simulator.origin.name,
            "location": simulator.origin.location,
            "egress_cost_per_gb": simulator.origin.egress_cost_per_gb
        },
        "edges": edges_data,
        "regions": [r.dict() for r in simulator.regions],
        "catalog": catalog_data,
        "popular_items": popular_items,
        "prefetch_logs": prefetch_logs,
        "total_requests": simulator.request_counter,
        "ml_status": {
            "is_trained": ml_trainer.model.is_trained,
            "r2_score": ml_trainer.model.training_r2_score,
            "mae": ml_trainer.model.training_mae,
            "feature_importances": ml_trainer.model.feature_importances_
        },
        "rl_bandit": {
            "avg_reward": round(float(np.mean(bandit_agent.rewards_history[-20:])), 3) if bandit_agent.rewards_history else 0.0,
            "total_steps": len(bandit_agent.rewards_history)
        }
    }

@app.post("/api/request")
def process_request(payload: SingleRequestPayload, request: Request):
    client_ip = request.client.host if request.client else "127.0.0.1"
    if not rate_limiter.is_allowed(client_ip):
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Token bucket empty.")

    simulator.request_counter += 1
    req = ClientRequest(
        request_id=f"req_{simulator.request_counter:04d}",
        user_region=payload.user_region,
        content_id=payload.content_id,
        timestamp=time.time()
    )

    try:
        content = simulator.origin.storage[payload.content_id]

        if payload.strategy == "rl_bandit":
            # Contextual Multi-Armed Bandit RL Routing
            context_map = {}
            lats = [e.latencies.get(payload.user_region, 100.0) for e in simulator.edges]
            costs = [e.bandwidth_cost_per_gb for e in simulator.edges]
            min_lat, max_lat = min(lats), max(lats)
            min_cost, max_cost = min(costs), max(costs)

            for edge in simulator.edges:
                lat = edge.latencies.get(payload.user_region, 100.0)
                norm_lat = 1.0 if max_lat == min_lat else 1.0 - ((lat - min_lat) / (max_lat - min_lat))
                norm_load = 1.0 - edge.current_load
                norm_cost = 1.0 if max_cost == min_cost else 1.0 - ((edge.bandwidth_cost_per_gb - min_cost) / (max_cost - min_cost))
                cache_hit_bin = 1.0 if edge.has_content(payload.content_id) else 0.0
                context_map[edge.id] = [norm_lat, norm_load, norm_cost, cache_hit_bin]

            selected_arm, ucb_scores = bandit_agent.select_arm(context_map)
            
            # Perform routing on chosen arm
            decision, prefetch_logs = simulator.process_single_request(req, strategy="adaptive")
            decision.selected_edge_id = selected_arm
            decision.selected_edge_name = [e.name for e in simulator.edges if e.id == selected_arm][0]
            decision.strategy_used = "rl_bandit"

            # Compute reward R in [0, 1]
            reward = (
                0.4 * (1.0 - (decision.total_latency_ms / 100.0)) +
                0.3 * (1.0 if decision.cache_hit else 0.0) +
                0.3 * (1.0 - (decision.total_cost_usd * 20.0))
            )
            reward = max(0.0, min(1.0, reward))
            bandit_agent.update(selected_arm, context_map[selected_arm], reward)
        else:
            decision, prefetch_logs = simulator.process_single_request(req, strategy=payload.strategy)

        # Log ML telemetry with Cyclical Features
        recent_reg_demand = sum(1 for (cid, reg) in simulator.learning_engine.regional_demand if reg == payload.user_region)
        recent_global_demand = simulator.learning_engine.popularity_scores.get(payload.content_id, 0.5) * 10.0
        ml_trainer.collector.add_event(
            region=payload.user_region,
            content_id=payload.content_id,
            content_size_mb=content.size_mb,
            category=content.category,
            recent_region_demand=recent_reg_demand,
            recent_content_demand=recent_global_demand,
            target_score=1.0 if decision.cache_hit else 0.5
        )

        # Generate HMAC Signed Token
        sig_token, expires_at = url_signer.generate_signed_token(content.id, client_ip, ttl_seconds=600)
        stream_url = f"/cdn/stream/{content.id}?edge_id={decision.selected_edge_id}&token={sig_token}&expires={expires_at}"
        
        return {
            "decision": decision.dict(),
            "prefetch_triggered": len(prefetch_logs) > 0,
            "prefetch_logs": [log.dict() for log in prefetch_logs],
            "signed_stream_url": stream_url
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/security/sign_url")
def generate_hmac_signed_url(payload: SignURLPayload):
    token, expires_at = url_signer.generate_signed_token(
        content_id=payload.content_id,
        client_ip=payload.client_ip,
        ttl_seconds=payload.ttl_seconds
    )
    signed_url = f"/cdn/stream/{payload.content_id}?token={token}&expires={expires_at}"
    return {
        "signed_url": signed_url,
        "token": token,
        "expires_at": expires_at
    }

@app.get("/cdn/stream/{content_id}")
def stream_real_file(
    content_id: str,
    edge_id: Optional[str] = "edge_mumbai",
    token: Optional[str] = None,
    expires: Optional[int] = None,
    request: Request = None
):
    client_ip = request.client.host if request and request.client else "127.0.0.1"

    # Enforce HMAC Signed Token Validation if provided or optional parameter
    if token and expires:
        is_valid = url_signer.validate_signed_token(content_id, client_ip, expires, token)
        if not is_valid:
            raise HTTPException(status_code=403, detail="Forbidden: Invalid or Expired HMAC Signature Token.")

    content = simulator.origin.storage.get(content_id)
    if not content:
        raise HTTPException(status_code=404, detail="Content not found")

    edge_proxy = real_edges.get(edge_id)
    if not edge_proxy:
        edge_proxy = list(real_edges.values())[0]

    filename = content.name
    file_bytes, cache_hit, local_path = edge_proxy.serve_file_bytes(filename)

    headers = {
        "X-CDN-Edge-Server": edge_proxy.edge_id,
        "X-CDN-Cache-Status": "HIT" if cache_hit else "MISS",
        "X-CDN-HMAC-Status": "VERIFIED" if token else "UNAUTHENTICATED",
        "Content-Disposition": f'inline; filename="{filename}"'
    }

    return Response(content=file_bytes, media_type="application/octet-stream", headers=headers)

@app.post("/api/ml/train")
def train_ml_model():
    metrics = ml_trainer.train_model()
    return metrics

@app.post("/api/batch_simulate")
def batch_simulate(payload: BatchSimPayload):
    decisions = []
    prefetch_count = 0
    for _ in range(payload.num_requests):
        req = simulator.generate_random_request()
        dec, logs = simulator.process_single_request(req, strategy=payload.strategy)
        decisions.append(dec.dict())
        prefetch_count += len(logs)

    return {
        "processed": len(decisions),
        "prefetch_triggered_count": prefetch_count,
        "latest_decision": decisions[-1] if decisions else None
    }

@app.post("/api/benchmark")
def run_benchmark(payload: BenchmarkPayload):
    results = simulator.run_benchmark(num_requests=payload.num_requests)
    return {
        "num_requests": payload.num_requests,
        "results": results
    }

@app.post("/api/reset")
def reset_network():
    simulator.reset()
    for proxy in real_edges.values():
        proxy.clear_cache()
    return {"status": "reset_complete"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)

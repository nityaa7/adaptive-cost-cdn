import time
from typing import Dict, List, Tuple
from cdn.models import (
    ClientRequest, EdgeServer, OriginServer, Content, RoutingDecision, ScoreBreakdown
)

class AdaptiveRouter:
    """
    Intelligent CDN Router supporting Multi-Objective Adaptive routing,
    Nearest-Edge routing, and Cheapest-Edge routing.
    """
    def __init__(self, origin: OriginServer, edges: List[EdgeServer]):
        self.origin = origin
        self.edges = {edge.id: edge for edge in edges}

    def route_request(
        self,
        request: ClientRequest,
        strategy: str = "adaptive",
        w_latency: float = 0.35,
        w_load: float = 0.20,
        w_cost: float = 0.25,
        w_cache: float = 0.20
    ) -> Tuple[RoutingDecision, Content]:
        """
        Routes a client request to the optimal Edge Server based on chosen strategy.
        """
        content = self.origin.storage.get(request.content_id)
        if not content:
            raise ValueError(f"Content ID '{request.content_id}' not found on Origin server.")

        candidate_edges = list(self.edges.values())
        if not candidate_edges:
            raise RuntimeError("No Edge servers registered in network.")

        if strategy == "nearest":
            selected_edge = min(
                candidate_edges,
                key=lambda e: e.latencies.get(request.user_region, 999.0)
            )
            scores = {e.id: ScoreBreakdown(latency_score=1.0, load_score=0.0, cost_score=0.0, cache_score=0.0, final_score=1.0) for e in candidate_edges}
        elif strategy == "cheapest":
            selected_edge = min(
                candidate_edges,
                key=lambda e: e.bandwidth_cost_per_gb
            )
            scores = {e.id: ScoreBreakdown(latency_score=0.0, load_score=0.0, cost_score=1.0, cache_score=0.0, final_score=1.0) for e in candidate_edges}
        else:  # Adaptive strategy
            selected_edge, scores = self._evaluate_adaptive(
                request=request,
                content=content,
                edges=candidate_edges,
                w_latency=w_latency,
                w_load=w_load,
                w_cost=w_cost,
                w_cache=w_cache
            )

        # Determine cache hit/miss status
        cache_hit = selected_edge.has_content(content.id)
        
        # Calculate Latencies
        user_latency = selected_edge.latencies.get(request.user_region, 50.0)
        # Load adds queuing delay (e.g. up to 40ms extra under full load)
        load_delay = selected_edge.current_load * 40.0
        
        if cache_hit:
            origin_fetch_ms = 0.0
            total_latency_ms = user_latency + load_delay
            selected_edge.touch_cache(content.id)
            origin_transfer_cost = 0.0
        else:
            # Cache MISS -> Must fetch from origin to Edge
            origin_fetch_ms = self.origin.origin_fetch_latency_ms.get(selected_edge.location, 60.0)
            total_latency_ms = user_latency + origin_fetch_ms + load_delay
            # Edge stores content in its cache
            selected_edge.store_cache(content)
            # Origin egress transfer cost
            origin_transfer_cost = (content.size_mb / 1024.0) * self.origin.egress_cost_per_gb

        # Edge to User bandwidth transfer cost
        edge_transfer_cost = (content.size_mb / 1024.0) * selected_edge.bandwidth_cost_per_gb
        total_cost_usd = edge_transfer_cost + origin_transfer_cost

        # Simulate small load increment on selected edge
        selected_edge.current_load = min(1.0, selected_edge.current_load + 0.02)
        selected_edge.active_connections += 1

        decision = RoutingDecision(
            request_id=request.request_id,
            selected_edge_id=selected_edge.id,
            selected_edge_name=selected_edge.name,
            cache_hit=cache_hit,
            total_latency_ms=round(total_latency_ms, 2),
            transfer_cost_usd=round(edge_transfer_cost, 6),
            origin_cost_usd=round(origin_transfer_cost, 6),
            total_cost_usd=round(total_cost_usd, 6),
            score_breakdown=scores[selected_edge.id],
            strategy_used=strategy
        )

        return decision, content

    def _evaluate_adaptive(
        self,
        request: ClientRequest,
        content: Content,
        edges: List[EdgeServer],
        w_latency: float,
        w_load: float,
        w_cost: float,
        w_cache: float
    ) -> Tuple[EdgeServer, Dict[str, ScoreBreakdown]]:
        """Calculates multi-objective scores across all edges and returns the winner."""
        # Collect raw values
        lats = [e.latencies.get(request.user_region, 100.0) for e in edges]
        loads = [e.current_load for e in edges]
        costs = [e.bandwidth_cost_per_gb for e in edges]

        min_lat, max_lat = min(lats), max(lats)
        min_load, max_load = min(loads), max(loads)
        min_cost, max_cost = min(costs), max(costs)

        scores: Dict[str, ScoreBreakdown] = {}
        best_edge = edges[0]
        best_score = -1.0

        for edge in edges:
            lat = edge.latencies.get(request.user_region, 100.0)
            # Normalize to [0, 1] where 1.0 is best (lowest latency/load/cost)
            norm_lat = 1.0 if max_lat == min_lat else 1.0 - ((lat - min_lat) / (max_lat - min_lat))
            norm_load = 1.0 if max_load == min_load else 1.0 - ((edge.current_load - min_load) / (max_load - min_load))
            norm_cost = 1.0 if max_cost == min_cost else 1.0 - ((edge.bandwidth_cost_per_gb - min_cost) / (max_cost - min_cost))
            cache_score = 1.0 if edge.has_content(content.id) else 0.0

            final_score = (
                (norm_lat * w_latency) +
                (norm_load * w_load) +
                (norm_cost * w_cost) +
                (cache_score * w_cache)
            )

            sb = ScoreBreakdown(
                latency_score=round(norm_lat, 3),
                load_score=round(norm_load, 3),
                cost_score=round(norm_cost, 3),
                cache_score=round(cache_score, 3),
                final_score=round(final_score, 3)
            )
            scores[edge.id] = sb

            if final_score > best_score:
                best_score = final_score
                best_edge = edge

        return best_edge, scores

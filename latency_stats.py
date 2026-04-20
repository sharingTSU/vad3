import statistics
import csv
import io
from typing import List, Dict, Any, Optional


class LatencyStats:
    def __init__(self):
        self.latencies: List[float] = []
        self.timestamps: List[float] = []
    
    def add_latency(self, latency_ms: float, timestamp_ms: Optional[float] = None):
        self.latencies.append(latency_ms)
        if timestamp_ms is None:
            import time
            timestamp_ms = time.time() * 1000
        self.timestamps.append(timestamp_ms)
    
    def get_count(self) -> int:
        return len(self.latencies)
    
    def get_mean(self) -> float:
        if not self.latencies:
            return 0.0
        return statistics.mean(self.latencies)
    
    def get_std(self) -> float:
        if len(self.latencies) < 2:
            return 0.0
        return statistics.stdev(self.latencies)
    
    def get_min(self) -> float:
        if not self.latencies:
            return 0.0
        return min(self.latencies)
    
    def get_max(self) -> float:
        if not self.latencies:
            return 0.0
        return max(self.latencies)
    
    def get_percentile(self, percentile: float) -> float:
        if not self.latencies:
            return 0.0
        
        sorted_latencies = sorted(self.latencies)
        index = (len(sorted_latencies) - 1) * percentile
        lower = int(index)
        upper = lower + 1
        weight = index - lower
        
        if lower >= len(sorted_latencies) - 1:
            return sorted_latencies[-1]
        
        if upper >= len(sorted_latencies):
            return sorted_latencies[lower]
        
        return sorted_latencies[lower] * (1 - weight) + sorted_latencies[upper] * weight
    
    def get_p50(self) -> float:
        return self.get_percentile(0.5)
    
    def get_p95(self) -> float:
        return self.get_percentile(0.95)
    
    def get_p99(self) -> float:
        return self.get_percentile(0.99)
    
    def get_all_statistics(self) -> Dict[str, Any]:
        return {
            "count": self.get_count(),
            "mean": self.get_mean(),
            "std": self.get_std(),
            "min": self.get_min(),
            "max": self.get_max(),
            "p50": self.get_p50(),
            "p95": self.get_p95(),
            "p99": self.get_p99()
        }
    
    def export_latency_data(self) -> str:
        output = io.StringIO()
        writer = csv.writer(output)
        
        writer.writerow(["index", "timestamp_ms", "latency_ms"])
        
        for i, (ts, latency) in enumerate(zip(self.timestamps, self.latencies)):
            writer.writerow([i, ts, latency])
        
        return output.getvalue()
    
    def clear(self):
        self.latencies = []
        self.timestamps = []

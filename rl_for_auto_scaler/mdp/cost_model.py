"""Real cloud resource cost model (vCPU + Memory GiB + Spot discount) for RL rewards & reporting."""

from __future__ import annotations

from dataclasses import dataclass

from ..config import CostConfig

HOURS_PER_MONTH = 730.0

# Reference cloud compute pricing presets in USD per hour: (vcpu_usd_per_hr, mem_gib_usd_per_hr)
CLOUD_PRICING_PRESETS: dict[str, tuple[float, float]] = {
    "aws_eks_fargate_seoul": (0.04656, 0.00511),
    "aws_eks_fargate_us_east": (0.04048, 0.004445),
    "gke_autopilot_seoul": (0.05340, 0.00590),
    "azure_aks_koreacentral": (0.04900, 0.00540),
}


@dataclass(frozen=True)
class ResourceCostEstimate:
    """Real infrastructure cost snapshot for a single MDP step."""

    hourly_cost_usd: float
    step_cost_usd: float
    monthly_cost_usd: float
    normalized_cost: float
    total_vcpu: float
    total_mem_gib: float
    spot_ratio: float

    def as_dict(self) -> dict[str, float]:
        return {
            "hourly_cost_usd": self.hourly_cost_usd,
            "step_cost_usd": self.step_cost_usd,
            "monthly_cost_usd": self.monthly_cost_usd,
            "normalized_cost": self.normalized_cost,
            "total_vcpu": self.total_vcpu,
            "total_mem_gib": self.total_mem_gib,
            "spot_ratio": self.spot_ratio,
        }


class ResourceCostModel:
    """Computes real USD infrastructure cost and normalized cost ratio for Method A rewards.

    Step USD cost:
        cost_step = replicas * (vcpu * P_vcpu + mem_gib * P_mem) * (1 - spot_ratio * spot_discount)
                    * (step_duration_sec / 3600)

    Normalized cost (for stable Q-learning reward scale):
        normalized_cost = cost_step / max_on_demand_cost_step
    """

    def __init__(self, config: CostConfig | None = None) -> None:
        self.config = config or CostConfig()
        self.vcpu_price_per_hour, self.mem_gib_price_per_hour = self._resolve_unit_prices()

    def _resolve_unit_prices(self) -> tuple[float, float]:
        cfg = self.config
        if cfg.provider == "custom":
            if cfg.vcpu_price_per_hour is None or cfg.mem_gib_price_per_hour is None:
                raise ValueError(
                    "provider='custom' requires both vcpu_price_per_hour and mem_gib_price_per_hour."
                )
            return float(cfg.vcpu_price_per_hour), float(cfg.mem_gib_price_per_hour)

        if cfg.provider not in CLOUD_PRICING_PRESETS:
            valid = ", ".join(sorted([*CLOUD_PRICING_PRESETS.keys(), "custom"]))
            raise ValueError(f"Unknown cost provider '{cfg.provider}'. Valid options: {valid}")

        preset_vcpu, preset_mem = CLOUD_PRICING_PRESETS[cfg.provider]
        vcpu_p = preset_vcpu if cfg.vcpu_price_per_hour is None else float(cfg.vcpu_price_per_hour)
        mem_p = preset_mem if cfg.mem_gib_price_per_hour is None else float(cfg.mem_gib_price_per_hour)
        return vcpu_p, mem_p

    def _on_demand_hourly_per_replica(
        self,
        vcpu_per_replica: float,
        mem_gib_per_replica: float,
    ) -> float:
        return (
            vcpu_per_replica * self.vcpu_price_per_hour
            + mem_gib_per_replica * self.mem_gib_price_per_hour
        )

    def estimate(
        self,
        replicas: int,
        max_replicas: int,
        vcpu_per_replica: float | None = None,
        mem_gib_per_replica: float | None = None,
        spot_ratio: float | None = None,
        step_duration_sec: float | None = None,
    ) -> ResourceCostEstimate:
        cfg = self.config
        vcpu = cfg.vcpu_per_replica if vcpu_per_replica is None else max(0.0, float(vcpu_per_replica))
        mem = cfg.mem_gib_per_replica if mem_gib_per_replica is None else max(0.0, float(mem_gib_per_replica))
        s_ratio = cfg.spot_ratio if spot_ratio is None else float(spot_ratio)
        s_ratio = min(1.0, max(0.0, s_ratio))
        s_discount = min(1.0, max(0.0, cfg.spot_discount))
        dt_sec = cfg.step_duration_sec if step_duration_sec is None else max(0.0, float(step_duration_sec))

        base_hourly_per_rep = self._on_demand_hourly_per_replica(vcpu, mem)
        effective_multiplier = 1.0 - s_ratio * s_discount

        hourly_cost = float(replicas) * base_hourly_per_rep * effective_multiplier
        step_cost = hourly_cost * (dt_sec / 3600.0)
        monthly_cost = hourly_cost * HOURS_PER_MONTH

        max_hourly_on_demand = float(max(1, max_replicas)) * base_hourly_per_rep
        if max_hourly_on_demand > 0.0:
            normalized = min(1.5, max(0.0, hourly_cost / max_hourly_on_demand))
        else:
            normalized = float(replicas) / float(max(1, max_replicas))

        return ResourceCostEstimate(
            hourly_cost_usd=float(hourly_cost),
            step_cost_usd=float(step_cost),
            monthly_cost_usd=float(monthly_cost),
            normalized_cost=float(normalized),
            total_vcpu=float(replicas) * vcpu,
            total_mem_gib=float(replicas) * mem,
            spot_ratio=s_ratio,
        )

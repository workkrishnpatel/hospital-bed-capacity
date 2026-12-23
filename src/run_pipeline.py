#!/usr/bin/env python3
"""
Run the hospital bed capacity pipeline.

Author: Krishn Patel
M.Sc. Mathematics, 2025 to 2027
Department of Mathematics, IIT Bombay
"""

from src.pipeline import run_pipeline


def main() -> None:
    metrics = run_pipeline()
    print("best_los_model", metrics["best_los_model"], metrics["los_models"][metrics["best_los_model"]])
    print(
        "best_occupancy_model",
        metrics["best_occupancy_model"],
        metrics["occupancy_models"][metrics["best_occupancy_model"]],
    )
    print("bottleneck_unit", metrics["bottleneck_unit"])
    print("boarding_cost_total", metrics["boarding"]["boarding_cost_total"])
    print("optimization", metrics["optimization"])


if __name__ == "__main__":
    main()

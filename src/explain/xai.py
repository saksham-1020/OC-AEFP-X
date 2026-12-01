import numpy as np

def sensor_contribution(X, recon, sensors):
    contrib = np.mean(np.abs(X - recon), axis=0)
    return dict(zip(sensors, contrib))
def temporal_degradation_score(errors):
    trend = np.mean(np.gradient(errors))
    accel = np.mean(np.gradient(np.gradient(errors)))
    return {
        "trend": float(trend),
        "acceleration": float(accel)
    }
def xai_report(sensor_scores, temporal_info, top_k=5):
    print("\n========== XAI REPORT ==========")
    print("Top contributing sensors:")

    sorted_sensors = sorted(
        sensor_scores.items(),
        key=lambda x: -x[1]
    )

    for s, v in sorted_sensors[:top_k]:
        print(f"  {s} : {v:.4f}")

    print("\nTemporal behavior:")
    print(f"  Trend        : {temporal_info['trend']:.6f}")
    print(f"  Acceleration : {temporal_info['acceleration']:.6f}")

    print("================================\n")

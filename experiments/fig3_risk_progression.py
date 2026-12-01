import numpy as np
import matplotlib.pyplot as plt

cycles = np.arange(1, 101)

baseline_risk = 0.3 + 0.002 * cycles
oc_aefp_risk = 0.25 + 0.003 * cycles

plt.figure()
plt.plot(cycles, baseline_risk, label='Baseline ML Model')
plt.plot(cycles, oc_aefp_risk, label='OC-AEFP (Proposed)')
plt.xlabel('Operational Cycles')
plt.ylabel('Risk Score')
plt.legend()
plt.grid(True)

plt.savefig("fig3_risk_progression.png", dpi=300)
plt.show()

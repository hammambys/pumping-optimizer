import pandas as pd
import numpy as np
from pathlib import Path

Path("data").mkdir(exist_ok=True)

# 96 = 24 hours * 4 => 4 days
slots = 96

# prices: base sinusoid + spike
t = np.arange(slots)
prices = 0.05 + 0.03 * (1 + np.sin(2 * np.pi * t / 96))
# add a midday spike
prices[36:40] += 0.12

rain = np.zeros(slots)
# a storm from slot 30..45
# light drizzle later
rain[30:46] = np.linspace(0.0, 10.0, 16)
rain[70:80] = 1.0

pd.DataFrame({"slot": t, "price": prices}).to_csv("data/prices.csv",
index=False)
pd.DataFrame({"slot": t, "rain_mm": rain}).to_csv("data/rain.csv",
index=False)

print("Wrote data")
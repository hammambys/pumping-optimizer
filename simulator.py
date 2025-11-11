import numpy as np


class SimpleTankSimulator:
    """One tank, one pump. Discrete 15-min steps. Units are arbitrary (m3).
    State:
    - level (m3)
    - pump_speed (0..1)
    Pumps: power ~= a * speed^1.5 (approx) -> energy cost
    """

    def __init__(self, capacity=1000.0, initial_level=500.0, pump_max_flow=50.0):
        self.capacity = capacity
        self.level = initial_level
        self.pump_speed = 0.0
        self.pump_max_flow = pump_max_flow

    def step(self, inflow, target_speed_pct, price_per_kwh=0.1):
        """Apply an action for one 15-min interval.
        target_speed_pct: 0-100
        inflow: m3 in this 15-min
        returns: dict with new level, energy_cost, overflow_flag
        """
        speed = max(0.0, min(100.0, target_speed_pct)) / 100.0
        self.pump_speed = speed
        # pump outflow is proportional to speed
        outflow = self.pump_max_flow * speed
        # mass balance
        self.level = max(0.0, min(self.capacity, self.level + inflow - outflow))
        # energy ~ k * speed^1.5 * duration
        duration_hours = 0.25
        k = 10.0  # arbitrary constant to convert speed to kW; tune later
        power_kw = k * (speed**1.5)
        energy_kwh = power_kw * duration_hours
        energy_cost = energy_kwh * price_per_kwh
        overflow = self.level >= self.capacity - 1e-6
        return {
            "level": self.level,
            "outflow": outflow,
            "energy_kwh": energy_kwh,
            "energy_cost": energy_cost,
            "overflow": overflow,
        }

    def get_state(self):
        return {
            "level": self.level,
            "pump_speed": self.pump_speed,
            "capacity": self.capacity,
        }

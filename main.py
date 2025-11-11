import streamlit as st
import pandas as pd
import time
from data import generate_data as _gen
from data import generate_data
from simulator import SimpleTankSimulator
from agents import MarketAgent, WeatherAgent, ProcessAgent, Coordinator

st.set_page_config(layout="wide")
st.title("FlowMind — Agentic Pump Optimizer")

# Load demo data
prices = pd.read_csv("data/prices.csv")
rain = pd.read_csv("data/rain.csv")

# UI controls
start_slot = st.sidebar.number_input(
    "Start slot", min_value=0, max_value=len(prices) - 1, value=0
)
num_steps = st.sidebar.number_input("Steps", min_value=1, max_value=48, value=24)
step_delay = st.sidebar.number_input(
    "Delay between ticks (sec, demo)", min_value=0.0, value=0.5
)

# init
sim = SimpleTankSimulator()
market = MarketAgent()
weather = WeatherAgent()
process = ProcessAgent()
coord = Coordinator()

# main panels
col1, col2 = st.columns([2, 1])
with col1:
    st.header("Tank Level")
    level_chart = st.line_chart()
    st.header("Electrecity Costs")
    cost_chart = st.line_chart()
    st.header("Speed")
    speed_chart = st.line_chart()
with col2:
    st.header("Agent Logs")
    st.subheader("Market agent")
    market_box = st.empty()
    st.subheader("Weather agent")
    weather_box = st.empty()
    st.subheader("Process agent")
    process_box = st.empty()
    st.subheader("Coordinator agent")
    coord_box = st.empty()

levels = []
costs = []
speed = []

slot = int(start_slot)

with st.sidebar:
    if st.button("Start"):
        for i in range(int(num_steps)):
            st.sidebar.write(f"Tick {i+1} (slot {slot})")

            # get price, if out of range use last known
            price = (
                float(prices.loc[slot, "price"])
                if slot < len(prices)
                else float(prices.iloc[-1]["price"])
            )
            # get rain, if out of range use 0
            rain_mm = float(rain.loc[slot, "rain_mm"]) if slot < len(rain) else 0.0

            # select next 8 prices and rain for agents
            price_window = prices.loc[slot : slot + 7, "price"].tolist()
            rain_window = rain.loc[slot : slot + 7, "rain_mm"].tolist()

            # run agents
            m_res = market.run(price_window)
            w_res = weather.run(rain_window)
            p_res = process.run(sim.get_state())

            # display agent outputs
            market_box.write(m_res.structured)
            weather_box.write(w_res.structured)
            process_box.write(p_res.structured)

            # coordinator takes decision and display it
            decision = coord.run(m_res, w_res, p_res)
            coord_box.subheader("Coordinator Decision")
            coord_box.write(decision)

            # determine speed based on decision
            target_speed = 0.0
            if isinstance(decision, dict) and decision.get("action"):
                action = decision.get("action")
                if action == "increase":
                    # increase to target speed from decision or default 60%
                    # should not exceed 100%
                    target_speed = min(100, decision.get("target_speed_pct", 60))
                elif action == "decrease":
                    # decrease to target speed from decision or default 10%
                    # should not go below 0%
                    target_speed = max(0, decision.get("target_speed_pct", 10))
                else:
                    # hold current speed or default 30%
                    target_speed = decision.get("target_speed_pct", 30)
            else:
                # last resort: if price < median -> 50%, else 20%
                target_speed = 50 if price < prices["price"].median() else 20

            # pass decision to simulator
            sim_out = sim.step(
                inflow=rain_mm, target_speed_pct=target_speed, price_per_kwh=price
            )

            # add data to charts
            levels.append(sim_out["level"])
            costs.append(sim_out["energy_cost"])
            speed.append(target_speed)
            level_chart.add_rows(pd.DataFrame({"level": levels}))
            cost_chart.add_rows(pd.DataFrame({"cost": costs}))
            speed_chart.add_rows(pd.DataFrame({"speed_pct": speed}))

            slot += 1

            # delay for visual purposes
            time.sleep(step_delay)

        st.success("Demo finished")

from dataclasses import dataclass
from typing import Dict, Any
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
import json
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Initialize model
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.0,
    max_tokens=300,
)


@dataclass
class AgentResult:
    role: str
    summary: str
    structured: Dict[str, Any]


class MarketAgent:
    system = (
        "You are the Market Agent. Given a sequence of 15-min electricity prices, "
        "classify each slot as cheap/moderate/expensive and identify high-volatility slots. "
        "Return JSON: 'classification', 'cheap_windows', 'notes'."
    )

    def run(self, prices):
        prompt = (
            f"{self.system}\n\nPrices (15-min slots): {prices}\nRespond with JSON only."
        )
        text = llm.invoke([HumanMessage(content=prompt)]).content
        parsed = safe_parse_json(text)
        summary = parsed.get("notes", "") if isinstance(parsed, dict) else ""
        return AgentResult(
            role="market",
            summary=summary,
            structured=parsed if isinstance(parsed, dict) else {"raw": text},
        )


class WeatherAgent:
    system = (
        "You are the Weather Agent. Given a rainfall forecast, estimate expected inflow for the next 6 hours (sixteen 15-min slots). "
        "Return JSON: 'inflow' (list of floats), 'probability_heavy_rain', 'notes'."
    )

    def run(self, rainfall_forecast_mm):
        prompt = f"{self.system}\n\nRainfall (mm per 15min): {rainfall_forecast_mm}\nRespond with JSON only."
        text = llm.invoke([HumanMessage(content=prompt)]).content
        parsed = safe_parse_json(text)
        return AgentResult(
            role="weather",
            summary=parsed.get("notes", "") if isinstance(parsed, dict) else "",
            structured=parsed if isinstance(parsed, dict) else {"raw": text},
        )


class ProcessAgent:
    system = (
        "You are the Process Agent. Given tank level, pump capacities, and downstream constraints, "
        "return safe recommended flow range for the next 15-min slot. Output JSON: 'min_flow', 'max_flow', 'must_hold_level', 'notes'."
    )

    def run(self, state):
        prompt = (
            f"{self.system}\n\nState:\n{json.dumps(state)}\nRespond with JSON only."
        )
        text = llm.invoke([HumanMessage(content=prompt)]).content
        parsed = safe_parse_json(text)
        return AgentResult(
            role="process",
            summary=parsed.get("notes", "") if isinstance(parsed, dict) else "",
            structured=parsed if isinstance(parsed, dict) else {"raw": text},
        )


class Coordinator:
    system = (
        "You are the Coordinator. You are given outputs from Market, Weather and Process agents (JSON). "
        "Create a 15-minute action decision: {'action':'increase'|'decrease'|'hold','target_speed_pct':0-100,'rationale':str}. Output JSON only."
        "high prices encourage decreasing speed, low prices encourage increasing speed"
        "heavy rain forecasts encourage increasing speed to avoid overflow, light rain encourages holding speed, no rain encourages decreasing speed"
    )

    def run(
        self,
        market_res: AgentResult,
        weather_res: AgentResult,
        process_res: AgentResult,
    ):
        prompt = f"{self.system}\n\nMarket:\n{json.dumps(market_res.structured)}\n\nWeather:\n{json.dumps(weather_res.structured)}\n\nProcess:\n{json.dumps(process_res.structured)}\nRespond with JSON only."
        text = llm.invoke([HumanMessage(content=prompt)]).content
        parsed = safe_parse_json(text)
        return parsed if isinstance(parsed, dict) else {"raw": text}


# helper
import re


def safe_parse_json(text: str):
    if not isinstance(text, str):
        return {"raw": str(text)}

    # find first {...} block
    match = re.search(r"\{.*\}", text, re.DOTALL)

    if match:
        candidate = match.group(0)
        try:
            return json.loads(candidate)
        except Exception:
            try:
                # try single quotes
                return json.loads(candidate.replace("'", '"'))
            except Exception:
                # fallback
                return {"raw": text}
    return {"raw": text}

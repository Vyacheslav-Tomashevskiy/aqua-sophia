# SPDX-License-Identifier: MIT
"""The documented failsafe must run when the Gemma API is unreachable.

SUBMISSION.md, "Safety: Rule-Based Fallback":
    "If Gemma crashes, the internet drops, or anything goes wrong with the AI,
     the system falls back to hardcoded SCADA rules ... The crops are NEVER
     unprotected."

Before the fix, that only held for `--no-gemma`: a brain that was constructed
fine but whose API later went down returned a single "brain offline" alert and
the rule-based protection never ran.
"""
import sys

import pytest
import requests

import config
import gemma_brain
import scada_loop
from gemma_brain import GemmaBrain, safety_net
from sensors import SensorReading


class RecordingSensor:
    """Stub backend whose reservoir is below RESERVOIR_CRITICAL_GAL."""

    def __init__(self, reservoir_gal):
        self.reservoir_gal = reservoir_gal
        self.pump_calls = []

    def read(self):
        return SensorReading(
            timestamp=1_789_000_000.0,
            flow_rate_lpm=config.FLOW_RATE_NOMINAL_LPM,
            ph=config.PH_TARGET,
            ec_ms=config.EC_TARGET_MS,
            water_temp_f=70.0,
            reservoir_1_gal=self.reservoir_gal,
            reservoir_2_gal=self.reservoir_gal,
            pump_running=True,
            ambient_temp_f=78.0,
            humidity_pct=65.0,
        )

    def set_pump(self, state):
        self.pump_calls.append(state)


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def dead_api(*args, **kwargs):
    raise requests.exceptions.ConnectionError("ollama not running")


def run_once(monkeypatch, tmp_path, sensor, post):
    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(scada_loop, "create_sensor", lambda mode: sensor)
    monkeypatch.setattr(config, "DATA_LOG_FILE", str(tmp_path / "sensor_data.csv"))
    monkeypatch.setattr(sys, "argv", ["scada_loop.py", "--once", "--no-camera"])
    scada_loop.main()


def test_offline_brain_still_shuts_pump_off_on_dry_reservoir(monkeypatch, tmp_path):
    sensor = RecordingSensor(config.RESERVOIR_CRITICAL_GAL - 0.3)

    run_once(monkeypatch, tmp_path, sensor, dead_api)

    assert sensor.pump_calls == [False], (
        "Gemma was unreachable with the reservoir below the critical level — "
        "the hardcoded failsafe must still shut the pump off"
    )


def test_online_brain_decisions_are_not_second_guessed(monkeypatch, tmp_path):
    sensor = RecordingSensor(config.RESERVOIR_CRITICAL_GAL - 0.3)
    payload = {
        "choices": [{
            "message": {
                "tool_calls": [{
                    "function": {
                        "name": "set_pump",
                        "arguments": '{"state": true, "reason": "topping off"}',
                    }
                }]
            }
        }]
    }

    run_once(monkeypatch, tmp_path, sensor, lambda *a, **kw: FakeResponse(payload))

    # Brain answered, so only its own call runs — no failsafe override.
    assert sensor.pump_calls == [True]


def test_evaluate_tracks_api_availability():
    brain = GemmaBrain(api_url="http://127.0.0.1:9/v1")
    assert brain.online is True

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(requests, "post", dead_api)
        calls = brain.evaluate("SENSOR READINGS: ...")

    assert brain.online is False
    assert calls[0]["name"] == "alert_farmer"

    payload = {"choices": [{"message": {"content": "looks fine"}}]}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(requests, "post", lambda *a, **kw: FakeResponse(payload))
        brain.evaluate("SENSOR READINGS: ...")

    assert brain.online is True


def test_safety_net_keeps_protective_calls_and_drops_no_action():
    nominal = SensorReading(
        timestamp=1_789_000_000.0,
        flow_rate_lpm=config.FLOW_RATE_NOMINAL_LPM,
        ph=config.PH_TARGET,
        ec_ms=config.EC_TARGET_MS,
        water_temp_f=70.0,
        reservoir_1_gal=4.0,
        reservoir_2_gal=4.0,
        pump_running=True,
        ambient_temp_f=78.0,
        humidity_pct=65.0,
    )
    dry = SensorReading(**{**nominal.to_dict(), "reservoir_1_gal": 0.2})

    assert safety_net(nominal) == []
    assert [c["name"] for c in safety_net(dry)] == ["set_pump", "alert_farmer"]
    assert gemma_brain.fallback_evaluate(nominal)[0]["name"] == "no_action"

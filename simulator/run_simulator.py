from pathlib import Path
from datetime import datetime, timezone

import asyncio
import json
import random
import httpx

from simulator.sensor import VirtualMachine


ROOT_DIR = Path(__file__).resolve().parent.parent

CONFIG_PATH = (
    ROOT_DIR / "configs" / "simulator_config.json"
)

LOG_DIR = ROOT_DIR / "artifacts" / "simulation"

LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = LOG_DIR / "predictions.jsonl"


# Load configuration
with open(CONFIG_PATH, encoding="utf-8") as file:

    config = json.load(file)


API_URL = config["api_url"]

MACHINE_COUNT = config["machine_count"]

INTERVAL = config["interval_seconds"]

ABNORMAL_RATE = config["abnormal_condition_rate"]

TIMEOUT = config["request_timeout_seconds"]


# Initialize random generator
rng = random.Random(config["random_seed"])


# Create virtual machines
machines = [

    VirtualMachine(
        machine_id=f"MG-{index + 1:03d}",
        machine_type=rng.choice(["L", "M", "H"]),
        rng=random.Random(rng.randrange(2**32))
    )

    for index in range(MACHINE_COUNT)
]


def save_prediction(record):

    with open(
        LOG_PATH,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(json.dumps(record) + "\n")


async def send_reading(client, machine):

    # Generate sensor readings
    sensor_data = machine.generate_reading(
        ABNORMAL_RATE
    )

    try:

        # Send readings to FastAPI
        response = await client.post(
            f"{API_URL}/predict",
            json=sensor_data
        )

        response.raise_for_status()

        prediction = response.json()

        timestamp = datetime.now(
            timezone.utc
        ).isoformat()

        # Combine input and prediction
        record = {
            "timestamp": timestamp,
            **sensor_data,
            **prediction
        }

        # Save prediction log
        save_prediction(record)

        score = prediction["failure_score"] * 100

        latency = prediction["inference_time_ms"]

        if prediction["prediction"] == 1:

            status = "ALERT - FAILURE DETECTED"

        else:

            status = "HEALTHY"

        print(
            f"[{machine.machine_id}] "
            f"Score: {score:6.2f}% | "
            f"Latency: {latency:7.2f} ms | "
            f"{status}"
        )

        return prediction

    except httpx.HTTPError as error:

        print(
            f"[ERROR] {machine.machine_id}: {error}"
        )

        return None


async def main():

    print("\n===== MACHINEGUARD AI SIMULATOR =====")

    print(f"Machines: {MACHINE_COUNT}")

    print(f"Interval: {INTERVAL} seconds")

    print(f"API: {API_URL}")

    print("Press Ctrl+C to stop.\n")

    cycle = 0

    async with httpx.AsyncClient(
        timeout=TIMEOUT
    ) as client:

        # Verify API health
        health = await client.get(
            f"{API_URL}/health"
        )

        health.raise_for_status()

        print("[PASS] API connection established")

        while True:

            cycle += 1

            print(f"\n===== SIMULATION CYCLE {cycle} =====")

            # Send readings concurrently
            results = await asyncio.gather(

                *[
                    send_reading(client, machine)

                    for machine in machines
                ]
            )

            successful = [
                result for result in results
                if result is not None
            ]

            failures = sum(
                result["prediction"] == 1
                for result in successful
            )

            healthy = len(successful) - failures

            errors = MACHINE_COUNT - len(successful)

            print("\nCycle Summary:")

            print(f"Healthy: {healthy}")

            print(f"Failure alerts: {failures}")

            print(f"Request errors: {errors}")

            await asyncio.sleep(INTERVAL)


if __name__ == "__main__":

    try:

        asyncio.run(main())

    except KeyboardInterrupt:

        print("\nSimulation stopped successfully.")

        print(f"Prediction logs: {LOG_PATH}")

    except httpx.HTTPError as error:

        print(f"\nAPI connection failed: {error}")
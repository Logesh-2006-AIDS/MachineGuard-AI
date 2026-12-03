import httpx

BASE_URL = "http://127.0.0.1:8000"

sensor_data = {
    "machine_id": "MG-002",
    "machine_type": "L",
    "air_temperature": 303.5,
    "process_temperature": 310.5,
    "rotational_speed": 1400,
    "torque": 65.0,
    "tool_wear": 220
}

with httpx.Client(timeout=30.0) as client:

    # Test API health
    response = client.get(f"{BASE_URL}/health")
    response.raise_for_status()

    print("\n===== API HEALTH =====")
    print(response.json())

    # Test model information
    response = client.get(f"{BASE_URL}/model/info")
    response.raise_for_status()

    print("\n===== MODEL INFORMATION =====")
    print(response.json())

    # Test machine failure prediction
    response = client.post(
        f"{BASE_URL}/predict",
        json=sensor_data
    )
    response.raise_for_status()

    print("\n===== PREDICTION RESPONSE =====")

    for key, value in response.json().items():
        print(f"{key}: {value}")

    print("\nAll API tests passed successfully!")
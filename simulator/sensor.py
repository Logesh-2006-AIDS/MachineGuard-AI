import random


class VirtualMachine:

    def __init__(self, machine_id, machine_type, rng):

        self.machine_id = machine_id
        self.machine_type = machine_type
        self.rng = rng

        self.tool_wear = rng.randint(0, 80)

    def generate_reading(self, abnormal_rate=0.15):

        # Determine simulated operating condition
        abnormal = self.rng.random() < abnormal_rate

        # Simulate gradual tool wear
        self.tool_wear += self.rng.randint(1, 4)

        # Simulate tool replacement
        if self.tool_wear > 250:
            self.tool_wear = 0

        if abnormal:

            # Abnormal operating conditions
            air_temperature = self.rng.uniform(301, 304)

            process_temperature = self.rng.uniform(309, 314)

            rotational_speed = self.rng.randint(1200, 1450)

            torque = self.rng.uniform(55, 75)

            tool_wear = self.rng.randint(190, 250)

        else:

            # Normal operating conditions
            air_temperature = self.rng.uniform(296, 301)

            process_temperature = (
                air_temperature
                + self.rng.uniform(8, 12)
            )

            rotational_speed = self.rng.randint(1450, 1750)

            torque = self.rng.uniform(30, 50)

            tool_wear = self.tool_wear

        return {
            "machine_id": self.machine_id,

            "machine_type": self.machine_type,

            "air_temperature":
                round(air_temperature, 2),

            "process_temperature":
                round(process_temperature, 2),

            "rotational_speed":
                rotational_speed,

            "torque":
                round(torque, 2),

            "tool_wear":
                tool_wear
        }
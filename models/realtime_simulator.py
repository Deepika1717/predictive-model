import random
import time

while True:

    temperature = random.uniform(60,80)
    pressure = random.uniform(1.5,3)
    motor_speed = random.randint(1200,1600)

    energy = random.uniform(120,160)

    print("Temperature:",temperature)
    print("Pressure:",pressure)
    print("Motor Speed:",motor_speed)
    print("Energy:",energy)

    print("-----")

    time.sleep(2)
from gpiozero import MotionSensor
from time import sleep

pir = MotionSensor(26)
print("Monitoring GPIO 4...")

while True:
    if pir.is_active:
        print("SIGNAL DETECTED!")
    else:
        print("No signal.")
    sleep(0.5)

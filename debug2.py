from gpiozero import MotionSensor
from time import sleep

pir = MotionSensor(26)
print("Initial state: {}".format("Active" if pir.value else "Inactive"))

while True:
    if pir.motion_detected:
        print("Motion detected!")
    else:
        print("No motion. ({} V)".format(pir.value), end='\r')
    sleep(0.2)

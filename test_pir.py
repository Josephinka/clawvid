from gpiozero import MotionSensor
from time import sleep

pir = MotionSensor(26)

print("Monitoring...")

while True:
    if pir.motion_detected:
        print("MOTION DETECTED!")
    else:
        print("Monitoring... (no motion)", end='\r')
    sleep(0.2)

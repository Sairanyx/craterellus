"""PS5 controller for the Tello

movement()     -> side front height turn each from -SPEED to SPEED and 0 when let go
new_presses()  -> buttons just pressed X (take off) O (land) OPTION (emergency stop so the drone drops)

Test alone with uv run app/drone/controller.py once the controller is connected by Bluetooth or wire
"""

import pygame

# Button numbers on the DualSense

X = 0                      # take off
O = 1                      # land
OPTION = 9                 # emergency stop

# Stick axes

# Movement

LEFT_STICK_SIDE = 0        # drone slides left / right
LEFT_STICK_UP_DOWN = 1     # drone flies forward / back

# Turn and height

RIGHT_STICK_SIDE = 3       # drone turns
RIGHT_STICK_UP_DOWN = 4    # drone climbs / descends

# Speed and joystick sensitivity

SPEED = 50                 # max speed is 100 so be careful going over 80
DEADZONE = 0.15            # stick sensitivity from 0 to 1 so be careful changing it too

pygame.init()

controller = pygame.joystick.Joystick(0)    # the first and only controller connected


# Sticks and speed

def stick(axis):
    value = controller.get_axis(axis)    # -1.0 to 1.0
    if abs(value) < DEADZONE:            # a tiny push or a resting stick counts as 0
        return 0
    return int(value * SPEED)            # -50 to 50 when the speed is 50


def movement():
    pygame.event.pump()                  # gets the newest stick position
    side = stick(LEFT_STICK_SIDE)
    front = -stick(LEFT_STICK_UP_DOWN)   # stick up gives -1 so we flip it and up means forward
    height = -stick(RIGHT_STICK_UP_DOWN) # same here so up means climb
    turn = stick(RIGHT_STICK_SIDE)
    return side, front, height, turn


held_before = []                         # buttons held at the last check


def new_presses():
    global held_before
    pygame.event.pump()

    # 1. Buttons held down right now

    held_now = []
    for button in (X, O, OPTION):
        if controller.get_button(button):
            held_now.append(button)

    # 2. Buttons that were not held last time are the new presses

    new = []
    for button in held_now:
        if button not in held_before:
            new.append(button)

    # 3. Store it for next time

    held_before = held_now
    return new


if __name__ == "__main__":               # test alone and print the presses and stick values
    import time
    while True:
        presses = new_presses()
        moves = movement()
        if presses or moves != (0, 0, 0, 0):
            print(presses, moves)
        time.sleep(0.2)

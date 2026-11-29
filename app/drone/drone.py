"""
Connection to the Tello drone that connects takes off lands moves and streams video
"""

from djitellopy import Tello

MIN_BATTERY = 20   # the Tello allows 10% but we stop at 20% to be safe

tello = Tello()            # one drone shared by all functions below
frame_read = None          # the video reader set by start_video()


def connect():
    tello.connect()
    print(f"Battery: {tello.get_battery()}%")


def take_off():
    if tello.get_battery() < MIN_BATTERY:
        print("Battery too low, insert higher charged battery or charge this one")
        return
    tello.takeoff()


def land():
    if tello.is_flying:                       # landing while on the ground would error
        tello.land()


def emergency():
    tello.emergency()                         # motors off at once and the drone drops


def move(side, front, height, turn):
    if tello.is_flying:
        tello.send_rc_control(side, front, height, turn)   # each from -100 to 100 like the sticks


def start_video():
    global frame_read
    tello.streamon()                          # the camera starts sending video
    frame_read = tello.get_frame_read()       # keeps the newest frame in the background


def get_frame():
    return frame_read.frame                   # newest camera frame in RGB


def stop():
    land()
    tello.end()                               # closes the connection and the video


if __name__ == "__main__":                    # test alone to connect and show the battery then close
    connect()
    stop()

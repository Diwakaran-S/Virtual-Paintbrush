import cv2
import numpy as np
from utils.hand_tracker import HandTracker

cap = cv2.VideoCapture(0)

tracker = HandTracker()

canvas = None

xp, yp = 0,0

draw_color = (255,0,255)

brush = 15
eraser = 50

HEADER_HEIGHT = 80


while True:

    ret, frame = cap.read()
    frame = cv2.flip(frame,1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    frame = tracker.find_hands(frame)

    landmarks = tracker.get_landmarks(frame)

    # -------- Draw Color Palette --------

    cv2.rectangle(frame,(0,0),(160,HEADER_HEIGHT),(255,0,0),-1)
    cv2.rectangle(frame,(160,0),(320,HEADER_HEIGHT),(0,255,0),-1)
    cv2.rectangle(frame,(320,0),(480,HEADER_HEIGHT),(0,0,255),-1)
    cv2.rectangle(frame,(480,0),(640,HEADER_HEIGHT),(0,0,0),-1)

    cv2.putText(frame,"BLUE",(40,50),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    cv2.putText(frame,"GREEN",(180,50),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    cv2.putText(frame,"RED",(360,50),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)
    cv2.putText(frame,"ERASER",(520,50),cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,255,255),2)

    if len(landmarks) != 0:

        x1,y1 = landmarks[8][1:]   # index finger
        x2,y2 = landmarks[12][1:]  # middle finger

        # Detect finger states
        index_up = y1 < landmarks[6][2]
        middle_up = y2 < landmarks[10][2]

        # -------- Selection Mode --------
        if index_up and middle_up:

            xp, yp = 0,0

            if y1 < HEADER_HEIGHT:

                if 0 < x1 < 160:
                    draw_color = (255,0,0)

                elif 160 < x1 < 320:
                    draw_color = (0,255,0)

                elif 320 < x1 < 480:
                    draw_color = (0,0,255)

                elif 480 < x1 < 640:
                    draw_color = (0,0,0)

        # -------- Drawing Mode --------
        elif index_up and not middle_up:

            if y1 > HEADER_HEIGHT:

                if xp == 0 and yp == 0:
                    xp, yp = x1, y1

                if draw_color == (0,0,0):

                    cv2.line(canvas,(xp,yp),(x1,y1),(0,0,0),eraser)

                else:

                    cv2.line(canvas,(xp,yp),(x1,y1),draw_color,brush)

                xp, yp = x1, y1

        else:
            xp, yp = 0,0


    # -------- Merge Canvas --------

    gray = cv2.cvtColor(canvas,cv2.COLOR_BGR2GRAY)

    _,inv = cv2.threshold(gray,50,255,cv2.THRESH_BINARY_INV)

    inv = cv2.cvtColor(inv,cv2.COLOR_GRAY2BGR)

    frame = cv2.bitwise_and(frame,inv)
    frame = cv2.bitwise_or(frame,canvas)

    cv2.imshow("Virtual Paintbrush",frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
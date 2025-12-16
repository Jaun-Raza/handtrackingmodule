import cv2
import mediapipe as mp
import time
import math

class handDetector():
    def __init__(self, mode=False, maxHands=2, modelComplexity=1, detectionCon=0.5, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.modelComplexity = modelComplexity
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpDraw = mp.solutions.drawing_utils
        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(self.mode, self.maxHands, self.modelComplexity, self.detectionCon, self.trackCon)

    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)
        # print(results.multi_hand_landmarks) # so what's this, the landmarks of both hands multi hands

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        
        return img

    def findPosition(self, img, handNo=0, draw=True):
        lmList = []

        if self.results.multi_hand_landmarks:
            myHand = self.results.multi_hand_landmarks[handNo]

            for id, lm in enumerate(myHand.landmark):
                # print(id, lm) # this is like x and y and their ID like 20 of them, ykyk
            
                h, w, c = img.shape
                cx, cy = int(lm.x*w), int(lm.y*h)
                lmList.append([cx, cy])

                if draw:
                    if id == 4: 
                        cv2.circle(img, (cx, cy), 15, (0, 0,0), cv2.FILLED)
                    if id == 8: 
                        cv2.circle(img, (cx, cy), 15, (0, 0,0), cv2.FILLED)

        return lmList

def main(): 
    cap = cv2.VideoCapture(0)

    pTime = 0
    cTime = 0
    detector = handDetector(
        maxHands=2
    )

    while True:
        success, img = cap.read()
        img = detector.findHands(img)
        positions = detector.findPosition(img)
        if len(positions) != 0:
            # print(positions[4])
            # print(positions[8])
            cv2.line(img, positions[4], positions[8], (0, 255, 0), 5)

            # distance
            dx = positions[8][0] - positions[4][0]
            dy = positions[8][1] - positions[4][1]
            distance = math.floor(math.sqrt((dx * dx) + (dy * dy))) # what here is hapening is a method for calculating distance in 2d Space from 2 points (x1, y1) and (x2, y2)

            minDis = 20
            maxDis = 100

            volume = 0

            if distance <= minDis:
                volume = 0
            elif distance >= maxDis:
                volume = 100
            else: 
                volume = int(((distance - minDis) / (maxDis - minDis)) * 100) # Linear interpolation provide values ranging my minimum and maximum distance

            print(volume)

        cTime = time.time()
        fps = 1/(cTime-pTime)
        pTime = cTime

        cv2.putText(img, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 2)

        cv2.imshow("Image", img)
        cv2.waitKey(1)

if __name__ == "__main__":
    main()

from datetime import datetime
import pyttsx3
from keras.models import load_model
import cv2
import numpy as np
import mediapipe as mp
import os

def inFrame(lst):
    if lst[28].visibility > 0.6 and lst[27].visibility > 0.6 and lst[15].visibility > 0.6 and lst[16].visibility > 0.6:
        return True
    return False

model = load_model(r"C:\Users\ics\Desktop\internship\yogaproject\model2.h5")
label = np.load(r"C:\Users\ics\Desktop\internship\yogaproject\labels2.npy")

startingpose = "balance"

holistic = mp.solutions.pose
holis = holistic.Pose()
drawing = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

im = cv2.imread(r"C:\Users\ics\Desktop\internship\yogaproject\image\balance.jpg")
im = cv2.resize(im, (640, 480))
cv2.imshow("window", im)
cv2.waitKey(3000)

engine = pyttsx3.init()
engine.setProperty('rate', 145)
engine.say("try this pose")
engine.runAndWait()

def speak(text):
    os.system(f'powershell -c "Add-Type -AssemblyName System.Speech; '
              f'(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak(\'{text}\')"')

while True:
    lst = []

    ret, frm = cap.read()
    if not ret:
        break

    window = np.zeros((940, 940, 3), dtype="uint8")
    frm = cv2.flip(frm, 1)

    res = holis.process(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB))
    frm = cv2.blur(frm, (4, 4))

    if res.pose_landmarks and inFrame(res.pose_landmarks.landmark):
        for i in res.pose_landmarks.landmark:
            lst.append(i.x - res.pose_landmarks.landmark[0].x)
            lst.append(i.y - res.pose_landmarks.landmark[0].y)

        lst = np.array(lst).reshape(1, -1)

        p = model.predict(lst)
        pred = label[np.argmax(p)]

        if p[0][np.argmax(p)] > 0.9:
            print(p[0][np.argmax(p)], "score")
            print(pred, "result", startingpose)

            cv2.putText(window, pred, (180, 180), cv2.FONT_ITALIC, 1.3, (0, 255, 0), 2)
            speak("Detected pose is " + pred)

            if startingpose != pred:
                speak("Your pose is wrong")

                if startingpose == "balance":
                    im = cv2.imread(r"C:\Users\ics\Desktop\internship\yogaproject\image\balance.jpg")

                    speak("""Stand straight and balance on one leg, placing the other foot on your inner thigh or calf.
Bring your hands together at your chest and keep your gaze forward.""")

                elif startingpose == "onelegstand":
                    im = cv2.imread(r"C:\Users\ics\Desktop\internship\yogaproject\image\onelegstand.jpg")

                    speak("""Stand upright and lift one foot onto the opposite leg while maintaining balance.
Keep your hands in a prayer position and breathe slowly.""")

                elif startingpose == "sitting":
                    im = cv2.imread(r"C:\Users\ics\Desktop\internship\yogaproject\image\sitting.jpg")

                    speak("""Sit cross-legged with your back straight and shoulders relaxed.
Rest your hands on your knees and focus on your breathing.""")

                elif startingpose == "Standing Balance":
                    im = cv2.imread(r"C:\Users\ics\Desktop\internship\yogaproject\image\Standing Balance.jpg")

                    speak("""Stand with feet apart and bend your knees as if sitting on a chair.
Extend your arms forward and keep your back straight.""")

                elif startingpose == "streching":
                    im = cv2.imread(r"C:\Users\ics\Desktop\internship\yogaproject\image\streching.jpg")

                    speak("""Lie on your stomach and place your hands under your shoulders.
Lift your chest upward while keeping your lower body on the floor.""")

                im = cv2.resize(im, (640, 480))
                cv2.imshow("window", im)
                cv2.waitKey(3000)

            else:
                speak("Your pose is ok")

                if startingpose == "balance":
                    im = cv2.imread(r"C:\Users\ics\Desktop\internship\yogaproject\image\onelegstand.jpg")
                    startingpose = "onelegstand"

                elif startingpose == "onelegstand":
                    im = cv2.imread(r"C:\Users\ics\Desktop\internship\yogaproject\image\sitting.jpg")
                    startingpose = "sitting"

                elif startingpose == "sitting":
                    im = cv2.imread(r"C:\Users\ics\Desktop\internship\yogaproject\image\Standing Balance.jpg")
                    startingpose = "Standing Balance"

                elif startingpose == "Standing Balance":
                    im = cv2.imread(r"C:\Users\ics\Desktop\internship\yogaproject\image\streching.jpg")
                    startingpose = "streching"

                elif startingpose == "streching":
                    im = cv2.imread(r"C:\Users\ics\Desktop\internship\yogaproject\image\balance.jpg")
                    startingpose = "balance"

                im = cv2.resize(im, (640, 480))
                cv2.imshow("window1", im)
                cv2.waitKey(3000)

                speak("try this pose " + startingpose)

        else:
            print(pred, "result")
            cv2.putText(window, pred, (180, 180), cv2.FONT_ITALIC, 1.3, (0, 255, 0), 2)
            cv2.putText(window, "Pose is either wrong or not trained", (100, 180),
                        cv2.FONT_ITALIC, 1.2, (0, 0, 255), 2)

    else:
        cv2.putText(frm, "Make Sure Full body visible", (100, 450),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

    drawing.draw_landmarks(
        frm,
        res.pose_landmarks,
        holistic.POSE_CONNECTIONS,
        connection_drawing_spec=drawing.DrawingSpec(color=(255, 255, 255), thickness=2),
        landmark_drawing_spec=drawing.DrawingSpec(color=(0, 0, 255), circle_radius=3, thickness=2)
    )

    cv2.imshow("window", frm)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
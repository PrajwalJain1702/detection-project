import cv2
import pyttsx3 

text = pyttsx3.init()
text.say("Hello, I am your assistant.")
text.runAndWait()

cap = cv2.VideoCapture(0)
cap.set(3,640)
cap.set(4,480)

classnames=[]
classFile = "installation\\coco.names"

with open(classFile,'rt') as f:
    classnames=f.read().strip().split('\n')

configPath = "installation\\ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
weightpath = "installation\\frozen_inference_graph.pb"


net = cv2.dnn_DetectionModel(weightpath,configPath)
net.setInputSize(320,320) 
net.setInputScale(1.0/ 127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)

while True:
    ret, img = cap.read()
    classIds, confs, bbox = net.detect(img,confThreshold=0.5)
    print(classIds,bbox)

    if len(classIds) != 0:
        for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
            cv2.rectangle(img, box, color=(0,255,0), thickness=2)
            cv2.putText(img, classnames[classId-1].upper(), (box[0]+10, box[1]+30),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)
            cv2.putText(img, str(round(confidence*100,2)), (box[0]+200, box[1]+30),
                        cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)

            # Speak inside the loop (for each detected object)
            rate = 150
            text.setProperty('rate', rate)  
            text.say(classnames[classId-1])
            text.runAndWait()

    cv2.imshow("Output", img)  
    if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
        break

        cap.release()
        cv2.destroyAllWindows()

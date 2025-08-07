import cv2
from facial_emotion_recognition import EmotionRecognition

er = EmotionRecognition(device='cpu')
cam = cv2.VideoCapture(0)

while True :
    _,img = cam.read()
    frame = er.recognise_emotion(img,return_type = 'BGR')
    cv2.imshow("Open Cv",frame)
    key = cv2.waitKey(10)
    if key == 27 :
        break
    
cam.release()
cv2.destroyAllWindows()

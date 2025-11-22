import cv2
import numpy as np

def preprocessHOG(gray):
    gray = cv2.resize(gray, (128, 128))
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray
def hogDescribe(gray, hog):
    if gray.dtype != np.uint8:
        gray = gray.astype("uint8")
    return hog.compute(gray)
def colorHistogram(img):
    hist = cv2.calcHist([img], [0,1,2], None, [16,16,16],[0,256, 0,256, 0,256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

target = cv2.imread("targetFace.png")
scene = cv2.imread("CROWDIDSNEY.jpg")
targetGray = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)
sceneGray  = cv2.cvtColor(scene,  cv2.COLOR_BGR2GRAY)

sceneBigColor = cv2.resize(scene, None, fx=2, fy=2)
sceneBigGray  = cv2.cvtColor(sceneBigColor, cv2.COLOR_BGR2GRAY)

cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
faces = cascade.detectMultiScale(sceneBigGray, scaleFactor=1.05, minNeighbors=3, minSize=(40,40))
print("Faces detected:", len(faces))

hog = cv2.HOGDescriptor(_winSize=(128,128), _blockSize=(16,16), _blockStride=(8,8), _cellSize=(8,8), _nbins=9)
targetPre = preprocessHOG(targetGray)
targetHog = hogDescribe(targetPre, hog)
targetHistogram = colorHistogram(target)

bestScore = float("inf")
bestFace  = None

for (x,y,w,h) in faces:
    faceColor = sceneBigColor[y:y+h, x:x+w]
    faceGray  = cv2.cvtColor(faceColor, cv2.COLOR_BGR2GRAY)
    faceGray = cv2.resize(faceGray, (128,128))
    faceColor = cv2.resize(faceColor, (128,128))
    facePre = preprocessHOG(faceGray)
    faceHog = hogDescribe(facePre, hog)
    faceHistogram = colorHistogram(faceColor)
    hogDist = np.linalg.norm(targetHog - faceHog)
    histogramDistance = cv2.compareHist(targetHistogram.astype("float32"), faceHistogram.astype("float32"), cv2.HISTCMP_BHATTACHARYYA)

    score = hogDist + 250 * histogramDistance
    print(score)
    if score < bestScore:
        bestScore = score
        bestFace  = (x,y,w,h)

if bestFace is not None:
    x,y,w,h = bestFace
    cv2.rectangle(sceneBigColor, (x,y),(x+w,y+h), (0,255,0), 2)
    print("Best score:", bestScore)
else:
    print("NO MATCH FOUND.")
cv2.imshow("Result", sceneBigColor)
cv2.waitKey(0)
cv2.destroyAllWindows()

import cv2
import sys

squares = []
SQUARE_SIZE = 20

def show_clicked(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        squares.append((x, y, SQUARE_SIZE))
        print(f"Квадрат ({x}, {y})")

script_name = sys.argv[0]
args = str(sys.argv[1])
print(f"args : {args}")

capture = cv2.VideoCapture(args)

if not capture.isOpened():
    print("ОШИБКА: Не удалось открыть видеофайл")
    sys.exit()

cv2.namedWindow('Video')
cv2.setMouseCallback('Video', show_clicked)

while True:
    ret, frame = capture.read()
    if not ret:
        print("Конец видео")
        break

    half = SQUARE_SIZE // 2
    for x, y, _ in squares:
        cv2.rectangle(frame, (x - half, y - half), (x + half, y + half), (0, 0, 255), 1)

    cv2.imshow('Video', frame)

    key = cv2.waitKey(1) & 0xFF
    if key in (ord('c'), ord('C')):
        squares.clear()
    elif key in (ord('q'), ord('Q')):
        break

capture.release()
cv2.destroyAllWindows()
import cv2
import numpy as np
import sys

def sort_corners(points):
    ordered = np.zeros((4, 2), dtype="float32")
    pt_sum = points.sum(axis=1)
    ordered[0] = points[np.argmin(pt_sum)]
    ordered[2] = points[np.argmax(pt_sum)]
    pt_diff = np.diff(points, axis=1)
    ordered[1] = points[np.argmin(pt_diff)]
    ordered[3] = points[np.argmax(pt_diff)]
    return ordered

src_video, target_video = sys.argv[1], sys.argv[2]
cam_cap = cv2.VideoCapture(target_video)
ins_cap = cv2.VideoCapture(src_video)

v_fps = cam_cap.get(cv2.CAP_PROP_FPS)
v_w = int(cam_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
v_h = int(cam_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
codec = cv2.VideoWriter_fourcc(*'mp4v')

out_writer = cv2.VideoWriter('result.mp4', codec, v_fps, (v_w, v_h))

success, base_frame = cam_cap.read()
if not success:
    sys.exit("Ошибка чтения видео")

base_gray = cv2.cvtColor(base_frame, cv2.COLOR_BGR2GRAY)
canny_edges = cv2.Canny(base_gray, 50, 150)
found_contours, _ = cv2.findContours(canny_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

target_contour = None
largest_area = 0

for c in found_contours:
    c_area = cv2.contourArea(c)
    if c_area < 10000:
        continue
    
    perimeter = cv2.arcLength(c, True)
    poly_approx = cv2.approxPolyDP(c, 0.02 * perimeter, True)
    
    if len(poly_approx) == 4 and c_area > largest_area:
        target_contour = poly_approx
        largest_area = c_area

if target_contour is None:
    sys.exit("Экран не найден")

screen_corners = sort_corners(target_contour.reshape(4, 2)).astype(np.float32)

initial_mask = np.zeros(base_gray.shape, np.uint8)
cv2.fillConvexPoly(initial_mask, screen_corners.astype(int), 255)

detector = cv2.ORB_create(2000)
kps_base, descs_base = detector.detectAndCompute(base_gray, initial_mask)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

_, sample_ins = ins_cap.read()
ins_h, ins_w = sample_ins.shape[:2]

ins_corners = np.array([
    [0, 0],
    [ins_w, 0],
    [ins_w, ins_h],
    [0, ins_h]
], dtype=np.float32)

H_initial = cv2.getPerspectiveTransform(ins_corners, screen_corners)

while True:
    has_cam, cam_img = cam_cap.read()
    if not has_cam:
        break

    has_ins, ins_img = ins_cap.read()
    if not has_ins:
        ins_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        _, ins_img = ins_cap.read()

    gray_img = cv2.cvtColor(cam_img, cv2.COLOR_BGR2GRAY)
    kps_curr, descs_curr = detector.detectAndCompute(gray_img, None)

    if descs_curr is None:
        out_writer.write(cam_img)
        continue

    all_matches = matcher.match(descs_base, descs_curr)
    all_matches = sorted(all_matches, key=lambda m: m.distance)
    top_matches = all_matches[:150]

    pts_src = np.float32([kps_base[m.queryIdx].pt for m in top_matches]).reshape(-1, 1, 2)
    pts_dst = np.float32([kps_curr[m.trainIdx].pt for m in top_matches]).reshape(-1, 1, 2)

    H_curr, _ = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, 5)
    if H_curr is None:
        out_writer.write(cam_img)
        continue

    H_final = H_curr @ H_initial

    warped_ins = cv2.warpPerspective(
        ins_img, H_final, (cam_img.shape[1], cam_img.shape[0])
    )

    transformed_corners = cv2.perspectiveTransform(
        ins_corners.reshape(-1, 1, 2), H_final
    )

    dyn_mask = np.zeros(cam_img.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(dyn_mask, transformed_corners.astype(int), 255)

    inv_mask = cv2.bitwise_not(dyn_mask)

    background = cv2.bitwise_and(cam_img, cam_img, mask=inv_mask)
    foreground = cv2.bitwise_and(warped_ins, warped_ins, mask=dyn_mask)

    output_frame = cv2.add(background, foreground)

    cv2.imshow("Overlay", output_frame)
    out_writer.write(output_frame)
    
    key_pressed = cv2.waitKey(1) & 0xFF
    if key_pressed in (ord('q'), ord('Q')):
        break

cam_cap.release()
ins_cap.release()
out_writer.release()
cv2.destroyAllWindows()
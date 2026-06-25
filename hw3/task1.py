import cv2
import numpy as np
import sys

if len(sys.argv) < 2:
    print("Использование: python main.py <путь_к_видео>")
    sys.exit(1)

video_stream = cv2.VideoCapture(sys.argv[1])
qr_engine = cv2.QRCodeDetector()

render_scale = 0.4
peak_angle_raw = 0.0
peak_angle_fixed = 0.0
initial_fail_angle = None
absolute_fail_angle = None
active_decode_flag = False
total_frames = 0
previous_angle = 0.0

def get_skew_angle(corners):
    if corners is None or len(corners) < 4:
        return 0.0
    
    coords = corners.astype(np.float32)
    top_len = np.linalg.norm(coords[1] - coords[0])
    right_len = np.linalg.norm(coords[2] - coords[1])
    bottom_len = np.linalg.norm(coords[3] - coords[2])
    left_len = np.linalg.norm(coords[0] - coords[3])
    
    mean_w = (top_len + bottom_len) / 2.0
    mean_h = (right_len + left_len) / 2.0
    
    if mean_w > 0 and mean_h > 0:
        side_ratio = min(mean_w, mean_h) / max(mean_w, mean_h)
        calculated_deg = (1.0 - side_ratio) * 90.0
        
        w_deviation = abs(top_len - bottom_len) / mean_w
        h_deviation = abs(right_len - left_len) / mean_h
        skew_factor = (w_deviation + h_deviation) / 2.0
        
        calculated_deg = calculated_deg * (1.0 + skew_factor)
        return min(90.0, max(0.0, calculated_deg))
    
    return 0.0

print("Обработка видео... Нажмите 'q' для выхода")
print("=" * 60)

while True:
    frame_valid, src_frame = video_stream.read()
    if not frame_valid:
        break
    
    total_frames += 1
    canvas = src_frame.copy()
    ang_now = 0.0
    
    payload, boundary, _ = qr_engine.detectAndDecode(src_frame)
    
    if payload and boundary is not None:
        pts_int = boundary[0].astype(int)
        for idx in range(len(pts_int)):
            cv2.line(canvas, tuple(pts_int[idx]), tuple(pts_int[(idx + 1) % len(pts_int)]), (0, 255, 0), 3)
        
        ang_now = get_skew_angle(boundary[0])
        previous_angle = ang_now
        
        if ang_now > peak_angle_raw:
            peak_angle_raw = ang_now
        
        print(f"Кадр {total_frames}: РАСПОЗНАНО | Угол: {ang_now:.1f}°")
        cv2.putText(canvas, "qr decoded", (250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(canvas, f"ang: {ang_now:.1f} deg", (250, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        active_decode_flag = True
        
    elif boundary is not None:
        pts_int = boundary[0].astype(int)
        for idx in range(len(pts_int)):
            cv2.line(canvas, tuple(pts_int[idx]), tuple(pts_int[(idx + 1) % len(pts_int)]), (0, 255, 255), 3)
        
        ang_now = get_skew_angle(boundary[0])
        previous_angle = ang_now
        
        cv2.putText(canvas, "QR FOUND but NOT DECODED", (250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(canvas, f"Angle: {ang_now:.1f} deg", (250, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        if active_decode_flag and initial_fail_angle is None:
            initial_fail_angle = ang_now
            print(f"\n!!! ПЕРВАЯ ПОТЕРЯ РАСПОЗНАВАНИЯ при угле {ang_now:.1f}° (кадр {total_frames}) !!!\n")
            active_decode_flag = False
        
        float_pts = boundary[0].astype(np.float32)
        ordered_box = np.zeros((4, 2), dtype=np.float32)
        coord_sums = float_pts.sum(axis=1)
        coord_diffs = np.diff(float_pts, axis=1)
        
        ordered_box[0] = float_pts[np.argmin(coord_sums)]
        ordered_box[2] = float_pts[np.argmax(coord_sums)]
        ordered_box[1] = float_pts[np.argmin(coord_diffs)]
        ordered_box[3] = float_pts[np.argmax(coord_diffs)]
        
        target_w = int(max(np.linalg.norm(ordered_box[1] - ordered_box[0]), np.linalg.norm(ordered_box[2] - ordered_box[3])))
        target_h = int(max(np.linalg.norm(ordered_box[3] - ordered_box[0]), np.linalg.norm(ordered_box[2] - ordered_box[1])))
        
        if target_w > 10 and target_h > 10:
            target_coords = np.array([[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]], dtype=np.float32)
            trans_mat = cv2.getPerspectiveTransform(ordered_box, target_coords)
            unskewed_patch = cv2.warpPerspective(src_frame, trans_mat, (target_w, target_h))
            
            if unskewed_patch is not None:
                fixed_payload, _, _ = qr_engine.detectAndDecode(unskewed_patch)
                if fixed_payload:
                    if ang_now > peak_angle_fixed:
                        peak_angle_fixed = ang_now
                    print(f"  -> КОРРЕКЦИЯ ПОМОГЛА! Угол: {ang_now:.1f}°")
                    cv2.putText(canvas, "Correction: SUCCESS", (250, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    
                    resized_patch = cv2.resize(unskewed_patch, (150, 150))
                    cv2.imshow('Corrected QR', resized_patch)
                else:
                    cv2.putText(canvas, "Correction: FAILED", (250, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                    
                    if absolute_fail_angle is None and initial_fail_angle is not None:
                        absolute_fail_angle = ang_now
                        print(f"\n!!! ОКОНЧАТЕЛЬНАЯ ПОТЕРЯ РАСПОЗНАВАНИЯ при угле {ang_now:.1f}° !!!")
                        print("QR код больше не распознается\n")
    else:
        cv2.putText(canvas, "NO QR CODE", (250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(canvas, f"Last angle: {previous_angle:.1f} deg", (250, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 2)
        
        if active_decode_flag and initial_fail_angle is None:
            initial_fail_angle = previous_angle
            print(f"\n!!! ПОТЕРЯ РАСПОЗНАВАНИЯ (QR пропал) при угле {previous_angle:.1f}° !!!\n")
            active_decode_flag = False
    
    cv2.putText(canvas, f"Max angle: {peak_angle_raw:.1f} deg", (10, canvas.shape[0] - 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(canvas, f"Max with corr: {peak_angle_fixed:.1f} deg", (10, canvas.shape[0] - 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    if initial_fail_angle:
        cv2.putText(canvas, f"First loss: {initial_fail_angle:.1f} deg", (10, canvas.shape[0] - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    if absolute_fail_angle:
        cv2.putText(canvas, f"Final loss: {absolute_fail_angle:.1f} deg", (10, canvas.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    scaled_view = cv2.resize(canvas, (int(canvas.shape[1] * render_scale), int(canvas.shape[0] * render_scale)))
    cv2.imshow('QR Code Detection', scaled_view)
    
    key_stroke = cv2.waitKey(30) & 0xFF
    if key_stroke in (ord('q'), ord('Q')):
        break

print("\n" + "=" * 60)
print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ:")
print("=" * 60)
print(f"Максимальный угол распознавания БЕЗ коррекции: {peak_angle_raw:.1f}°")
print(f"Максимальный угол распознавания С коррекцией: {peak_angle_fixed:.1f}°")

if initial_fail_angle:
    print(f"\n!!! ПЕРВАЯ ПОТЕРЯ РАСПОЗНАВАНИЯ: {initial_fail_angle:.1f}°")

if absolute_fail_angle:
    print(f"!!! ОКОНЧАТЕЛЬНАЯ ПОТЕРЯ (больше не распозналось): {absolute_fail_angle:.1f}°")

if peak_angle_fixed > peak_angle_raw:
    boost = peak_angle_fixed - peak_angle_raw
    print(f"\nУЛУЧШЕНИЕ ОТ КОРРЕКЦИИ: +{boost:.1f}°")

video_stream.release()
cv2.destroyAllWindows()
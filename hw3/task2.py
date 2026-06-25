import numpy as np
import cv2
import json
import os
import glob
import argparse
import uuid
from datetime import datetime


class Base:
    def __init__(self):
        pass

    def get_board(self):
        return {}

    def calibrate_by_images(self, source, calib_source, type_name):
        extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
        files = []
        for ext in extensions:
            files.extend(glob.glob(calib_source + ext))
        
        if files:
            img_data = cv2.imread(files[0])
            res = self._calibrate(img_data)
            res.update({
                "type": type_name,
                "source": source,
                "calibration_source": calib_source
            })
            return res
        return None

    def calibrate_by_video(self, source, calib_source, type_name, all_frames=False):
        device = calib_source
        if isinstance(device, str) and device.isdigit():
            device = int(device)
        
        stream = cv2.VideoCapture(device)
        success, frame = stream.read()
        stream.release()
        
        if success:
            res = self._calibrate(frame)
            res.update({
                "type": type_name,
                "source": source,
                "calibration_source": calib_source
            })
            return res
        return None

    def _calibrate(self, img):
        dimensions = img.shape
        center_point = (dimensions[1] / 2, dimensions[0] / 2)
        camera_matrix = np.array(
            [[dimensions[1], 0, center_point[0]],
             [0, dimensions[0], center_point[1]],
             [0, 0, 1]], dtype="double"
        )
        dist_coeffs = np.zeros((4, 1))
        r_vecs, t_vecs = [], []
        frame_res = {"w": dimensions[0], "h": dimensions[1]}

        print("--------------------")
        print("Camera Matrix: ", camera_matrix)
        print("Distortion Coefficients : ", dist_coeffs)
        print("--------------------")
        
        new_cam_matrix, roi = cv2.getOptimalNewCameraMatrix(
            camera_matrix,
            dist_coeffs,
            (frame_res['w'], frame_res['h']),
            1,
            (frame_res['w'], frame_res['h']),
        )
        return {
            "id": str(uuid.uuid4()),
            "camera_matrix": camera_matrix.tolist(),
            "optimal_camera_matrix": new_cam_matrix.tolist(),
            "roi": roi,
            "distortion": dist_coeffs.tolist(),
            "rvecs": [v.tolist() for v in r_vecs],
            "tvecs": [v.tolist() for v in t_vecs],
            "resolution": frame_res
        }


class Board:
    def __init__(self, pattern_size, save_images_path=None):
        self.pattern_size = pattern_size
        self.save_images_path = save_images_path
        self.all_corners = []
        self.all_obj_points = []
        self.all_images = []
        
    def _save_image(self, image, name):
        if self.save_images_path:
            os.makedirs(self.save_images_path, exist_ok=True)
            cv2.imwrite(os.path.join(self.save_images_path, name), image)
            
    def get_board(self):
        raise NotImplementedError


class ChessBoard(Board):
    def __init__(self, pattern_size=(9, 6), square_size=0.025, save_images_path=None):
        super().__init__(pattern_size, save_images_path)
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.001)
        self.square_size = square_size
        
        self.objp = np.zeros((self.pattern_size[1] * self.pattern_size[0], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:self.pattern_size[0], 0:self.pattern_size[1]].T.reshape(-1, 2) * self.square_size
        
        self.image_counter = 0

    def get_board(self):
        return {
            'type': 'chess',
            'pattern_size': self.pattern_size,
            'square_size': self.square_size,
        }

    def _detect_pattern(self, image):
        gray_scale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        frame_size = gray_scale.shape[::-1]
        
        found, detected_pts = cv2.findChessboardCorners(gray_scale, self.pattern_size, None)
        cv2.drawChessboardCorners(image, self.pattern_size, detected_pts, found)
        
        if found and detected_pts is not None and len(detected_pts):
            refined_pts = cv2.cornerSubPix(gray_scale, detected_pts, (11, 11), (-1, -1), self.criteria)
            return found, refined_pts, frame_size
        return False, None, frame_size
    
    def calibrate_by_images(self, images_path, source_type='rgb'):
        print("\n" + "*" * 50)
        print("Запуск калибровки по изображениям: Шахматы")
        print("*" * 50)
        
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
        image_files = []
        for ext in extensions:
            image_files.extend(glob.glob(os.path.join(images_path, ext)))
            image_files.extend(glob.glob(os.path.join(images_path, ext.upper())))
        
        if not image_files:
            print(f"Ошибка: Папка {images_path} не содержит подходящих изображений")
            return None
        
        print(f"Всего найдено файлов: {len(image_files)}")
        
        object_pts, image_pts = [], []
        detected_size = None
        valid_paths = []
        
        for index, path in enumerate(image_files, 1):
            print(f"\nАнализ файла {index}/{len(image_files)}: {os.path.basename(path)}")
            
            frame = cv2.imread(path)
            if frame is None:
                print("  Не удалось прочитать файл")
                continue
            
            status, points, size = self._detect_pattern(frame)
            detected_size = size 
            
            if status:
                object_pts.append(self.objp)
                image_pts.append(points)
                valid_paths.append(path)
                
                if self.save_images_path:
                    self._save_image(frame, f"chess_out_{self.image_counter:03d}.jpg")
                    self.image_counter += 1
                print(f"  ✓ Точки успешно определены. Количество: {len(points)}")
            else:
                print(f"  ✗ Шаблон не обнаружен. Проверьте параметры доски {self.pattern_size}")
        
        print("\n" + "*" * 50)
        print(f"Успешно обработано снимков: {len(object_pts)}")
        
        if len(object_pts) < 5:
            print("Ошибка: Для калибровки необходимо минимум 5 валидных изображений")
            return None
        
        print("\nРасчет параметров камеры...")
        status, camera_k, dist_d, rvecs, tvecs = cv2.calibrateCamera(
            object_pts, image_pts, detected_size, None, None
        )
        
        if not status:
            print("Критическая ошибка вычисления параметров!")
            return None
        
        accumulated_error = 0
        for i in range(len(object_pts)):
            reprojected_pts, _ = cv2.projectPoints(object_pts[i], rvecs[i], tvecs[i], camera_k, dist_d)
            accumulated_error += cv2.norm(image_pts[i], reprojected_pts, cv2.NORM_L2) / len(reprojected_pts)
        
        total_mean_error = accumulated_error / len(object_pts)
        
        print("\n" + "=" * 50)
        print("МЕТРИКИ КАЛИБРОВКИ")
        print("=" * 50)
        print(f"Матрица K:\n{camera_k}")
        print(f"\nДисторсия:\n{dist_d.ravel()}")
        print(f"\nОшибка перепроецирования: {total_mean_error:.6f}")
        print(f"Использовано кадров: {len(object_pts)}")
        print(f"Разрешение: {detected_size}")
        print("=" * 50)
        
        return {
            "camera_matrix": camera_k.tolist(),
            "distortion_coefficients": dist_d.tolist(),
            "mean_error": total_mean_error,
            "image_size": detected_size,
            "num_images": len(object_pts),
            "pattern_size": list(self.pattern_size),
            "square_size": self.square_size,
            "successful_images": valid_paths
        }
    
    def calibrate_by_video(self, source, source_type='rgb', all_frames=False):
        print("\n" + "*" * 50)
        print("Запуск калибровки по видеопотоку: Шахматы")
        print("*" * 50)
        
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        
        stream = cv2.VideoCapture(source)
        if not stream.isOpened():
            print(f"Ошибка: Не удалось подключиться к источнику {source}")
            return None
        
        print("Управление:")
        print("- [ENTER] - сохранить текущий кадр")
        print("- [ESC] или [Q] - запустить расчет калибровки")
        print()
        
        object_pts, image_pts = [], []
        saved_count = 0
        detected_size = None
        
        while True:
            success, frame = stream.read()
            if not success:
                print("Потеря видеопотока")
                break
            
            preview = frame.copy()
            status, points, size = self._detect_pattern(preview)
            detected_size = size
            
            cv2.putText(preview, f"Saved: {saved_count}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(preview, "ENTER: capture | ESC/Q: run", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            if status:
                cv2.putText(preview, "Pattern detected!", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow('Chessboard Calibration', preview)
            action = cv2.waitKey(1) & 0xFF
            
            if action == 13:
                if status and points is not None:
                    object_pts.append(self.objp)
                    image_pts.append(points)
                    saved_count += 1
                    
                    if self.save_images_path:
                        self._save_image(frame, f"v_chess_{saved_count:03d}.jpg")
                    print(f"Кадр {saved_count} добавлен в пул")
                else:
                    print("Предупреждение: Шаблон на кадре не виден")
                    
            elif action == 27 or action == ord('q'):
                break
        
        stream.release()
        cv2.destroyAllWindows()
        
        print("\n" + "*" * 50)
        print(f"Всего получено кадров: {saved_count}")
        
        if saved_count < 5:
            print("Ошибка: Недостаточно данных для калибровки")
            return None

        print("\nРасчет параметров камеры...")
        status, camera_k, dist_d, rvecs, tvecs = cv2.calibrateCamera(
            object_pts, image_pts, detected_size, None, None
        )
        
        if not status:
            print("Критическая ошибка вычисления параметров!")
            return None
        
        accumulated_error = 0
        for i in range(len(object_pts)):
            reprojected_pts, _ = cv2.projectPoints(object_pts[i], rvecs[i], tvecs[i], camera_k, dist_d)
            accumulated_error += cv2.norm(image_pts[i], reprojected_pts, cv2.NORM_L2) / len(reprojected_pts)
        
        total_mean_error = accumulated_error / len(object_pts)
        
        print("\n" + "=" * 50)
        print("МЕТРИКИ КАЛИБРОВКИ")
        print("=" * 50)
        print(f"Матрица K:\n{camera_k}")
        print(f"\nДисторсия:\n{dist_d.ravel()}")
        print(f"\nОшибка перепроецирования: {total_mean_error:.6f}")
        print("=" * 50)
        
        return {
            "camera_matrix": camera_k.tolist(),
            "distortion_coefficients": dist_d.tolist(),
            "mean_error": total_mean_error,
            "image_size": detected_size,
            "num_images": saved_count,
            "pattern_size": list(self.pattern_size),
            "square_size": self.square_size
        }


class CircleBoard(Board):
    def __init__(self, pattern_size=(4, 11), circle_diameter=0.015, circle_spacing=0.02, save_images_path=None):
        super().__init__(pattern_size, save_images_path)
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        self.circle_diameter = circle_diameter
        self.circle_spacing = circle_spacing
        
        cfg = cv2.SimpleBlobDetector_Params()
        cfg.filterByColor = True
        cfg.filterByArea = True
        cfg.minArea = 100
        cfg.maxArea = 10000
        cfg.minThreshold = 1
        cfg.maxThreshold = 200
        cfg.filterByCircularity = True
        cfg.minCircularity = 0.1
        cfg.filterByInertia = True
        cfg.minInertiaRatio = 0.001
        self.detector = cv2.SimpleBlobDetector_create(cfg)
        
        self.objp = self._generate_grid()
        self.image_counter = 0
    
    def _generate_grid(self):
        grid = np.zeros((self.pattern_size[1] * self.pattern_size[0], 3), np.float32)
        current_x = 0
        position_idx = 0
        for i in range(self.pattern_size[1]):
            current_y = 0 if i % 2 == 0 else self.circle_spacing / 2
            for k in range(self.pattern_size[0]):
                grid[position_idx] = (current_x, current_y + self.circle_spacing * k, 0)
                position_idx += 1
            current_x += self.circle_spacing / 2
        return grid
    
    def get_board(self):
        return {
            'type': 'circle',
            'pattern_size': self.pattern_size,
            'circle_diameter': self.circle_diameter,
            'circle_spacing': self.circle_spacing,
        }
    
    def _detect_pattern(self, image):
        gray_scale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        frame_size = gray_scale.shape[::-1]
        
        found, points = cv2.findCirclesGrid(
            gray_scale, self.pattern_size, 
            blobDetector=self.detector, 
            flags=cv2.CALIB_CB_ASYMMETRIC_GRID + cv2.CALIB_CB_CLUSTERING
        )
        cv2.drawChessboardCorners(image, self.pattern_size, points, found)
        
        if found and points is not None and len(points):
            return found, points, frame_size
        return False, None, frame_size
    
    def calibrate_by_images(self, images_path, source_type='rgb'):
        print("\n" + "*" * 50)
        print("Запуск калибровки по изображениям: Круги")
        print("*" * 50)
        
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        image_files = []
        for ext in extensions:
            image_files.extend(glob.glob(os.path.join(images_path, ext)))
            image_files.extend(glob.glob(os.path.join(images_path, ext.upper())))
        
        if not image_files:
            print(f"Ошибка: Папка {images_path} не содержит подходящих изображений")
            return None
        
        print(f"Всего найдено файлов: {len(image_files)}")
        
        object_pts, image_pts = [], []
        detected_size = None
        valid_paths = []
        
        for index, path in enumerate(image_files, 1):
            print(f"\nАнализ файла {index}/{len(image_files)}: {os.path.basename(path)}")
            
            frame = cv2.imread(path)
            if frame is None:
                continue
            
            status, points, size = self._detect_pattern(frame)
            detected_size = size
            
            if status:
                object_pts.append(self.objp)
                image_pts.append(points)
                valid_paths.append(path)
                
                if self.save_images_path:
                    self._save_image(frame, f"circles_out_{self.image_counter:03d}.jpg")
                    self.image_counter += 1
                print(f"  ✓ Сетка найдена. Количество точек: {len(points)}")
            else:
                print("  ✗ Круги не обнаружены")
        
        print(f"\nУспешно обработано снимков: {len(object_pts)}")
        
        if len(object_pts) < 5:
            print("Ошибка: Недостаточно данных для расчета")
            return None

        print("\nРасчет параметров камеры...")
        status, camera_k, dist_d, rvecs, tvecs = cv2.calibrateCamera(
            object_pts, image_pts, detected_size, None, None
        )
        
        if not status:
            print("Критическая ошибка вычисления параметров!")
            return None

        accumulated_error = 0
        for i in range(len(object_pts)):
            reprojected_pts, _ = cv2.projectPoints(object_pts[i], rvecs[i], tvecs[i], camera_k, dist_d)
            accumulated_error += cv2.norm(image_pts[i], reprojected_pts, cv2.NORM_L2) / len(reprojected_pts)
        
        total_mean_error = accumulated_error / len(object_pts)
        
        print("\n" + "=" * 50)
        print("МЕТРИКИ КАЛИБРОВКИ")
        print("=" * 50)
        print(f"Матрица K:\n{camera_k}")
        print(f"\nДисторсия:\n{dist_d.ravel()}")
        print(f"\nОшибка перепроецирования: {total_mean_error:.6f}")
        print("=" * 50)
        
        return {
            "camera_matrix": camera_k.tolist(),
            "distortion_coefficients": dist_d.tolist(),
            "mean_error": total_mean_error,
            "image_size": detected_size,
            "num_images": len(object_pts),
            "pattern_size": list(self.pattern_size),
            "circle_diameter": self.circle_diameter,
            "circle_spacing": self.circle_spacing,
            "successful_images": valid_paths
        }
    
    def calibrate_by_video(self, source, source_type='rgb', all_frames=False):
        print("\n" + "*" * 50)
        print("Запуск калибровки по видеопотоку: Круги")
        print("*" * 50)
        
        if isinstance(source, str) and source.isdigit():
            source = int(source)
        
        stream = cv2.VideoCapture(source)
        if not stream.isOpened():
            print(f"Ошибка: Не удалось подключиться к источнику {source}")
            return None
        
        print("Управление:")
        print("- [ENTER] - сохранить текущий кадр")
        print("- [ESC] или [Q] - запустить расчет калибровки")
        print()
        
        object_pts, image_pts = [], []
        saved_count = 0
        detected_size = None
        
        while True:
            success, frame = stream.read()
            if not success:
                break
            
            preview = frame.copy()
            status, points, size = self._detect_pattern(preview)
            detected_size = size
            
            cv2.putText(preview, f"Saved: {saved_count}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if status:
                cv2.putText(preview, "Circle board detected!", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            cv2.imshow('Circle Board Calibration', preview)
            action = cv2.waitKey(1) & 0xFF
            
            if action == 13 and status:
                object_pts.append(self.objp)
                image_pts.append(points)
                saved_count += 1
                print(f"Кадр {saved_count} добавлен в пул")
            elif action == 27 or action == ord('q'):
                break
        
        stream.release()
        cv2.destroyAllWindows()
        
        if saved_count < 5:
            print("Ошибка: Недостаточно данных для расчета")
            return None
        
        print("\nРасчет параметров камеры...")
        status, camera_k, dist_d, rvecs, tvecs = cv2.calibrateCamera(
            object_pts, image_pts, detected_size, None, None
        )
        
        accumulated_error = 0
        for i in range(len(object_pts)):
            reprojected_pts, _ = cv2.projectPoints(object_pts[i], rvecs[i], tvecs[i], camera_k, dist_d)
            accumulated_error += cv2.norm(image_pts[i], reprojected_pts, cv2.NORM_L2) / len(reprojected_pts)
        
        total_mean_error = accumulated_error / len(object_pts)
        
        print("\n" + "=" * 50)
        print("МЕТРИКИ КАЛИБРОВКИ")
        print("=" * 50)
        print(f"Ошибка перепроецирования: {total_mean_error:.6f}")
        print("=" * 50)
        
        return {
            "camera_matrix": camera_k.tolist(),
            "distortion_coefficients": dist_d.tolist(),
            "mean_error": total_mean_error,
            "image_size": detected_size,
            "num_images": saved_count
        }


class Calibration:
    def __init__(self, calib_input, source_type, board_type, save_images, all_frames, 
                 pattern_size=(9, 6), square_size=0.025, circle_params=None):
        self.calib_input = calib_input
        self.input_type = self._check_media_type(calib_input)
        self.all_frames = all_frames
        self.source_type = source_type
        
        if self.input_type == 'video' and isinstance(calib_input, str) and calib_input.isdigit():
            self.calib_input = int(self.calib_input)
        
        selected_type = board_type.lower()
        if "chess" in selected_type:
            self.board = ChessBoard(pattern_size=pattern_size, square_size=square_size, 
                                    save_images_path=save_images)
        elif "circle" in selected_type:
            if circle_params:
                self.board = CircleBoard(
                    pattern_size=circle_params.get('pattern_size', (4, 11)),
                    circle_diameter=circle_params.get('circle_diameter', 0.015),
                    circle_spacing=circle_params.get('circle_spacing', 0.02),
                    save_images_path=save_images
                )
            else:
                self.board = CircleBoard(save_images_path=save_images)
        else:
            print(f"Предупреждение: Неизвестный тип '{board_type}', выбран режим шахматной доски")
            self.board = ChessBoard(pattern_size=pattern_size, square_size=square_size,
                                    save_images_path=save_images)
    
    def _check_media_type(self, data):
        if isinstance(data, str):
            if os.path.isdir(data):
                return 'images'
            elif os.path.isfile(data):
                return 'video'
        return 'video'
    
    def calibrate(self):
        if self.board is None:
            print("Ошибка: модуль доски не инициализирован")
            return None
        
        if self.input_type == 'video':
            return self.board.calibrate_by_video(self.calib_input, self.source_type, self.all_frames)
        elif self.input_type == 'images':
            return self.board.calibrate_by_images(self.calib_input, self.source_type)
        else:
            print("Ошибка: неопределенный тип входного источника")
            return None
    
    def save(self, path, data):
        if data is None:
            print("Ошибка: нет данных для записи")
            return
        
        os.makedirs(path, exist_ok=True)
        
        timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M-%S")
        filename = f"calibration__{timestamp}.json"
        destination = os.path.join(path, filename)

        payload = {
            "cameras": [data],
            "board": self.board.get_board() if self.board else None,
            "calibration_date": timestamp
        }
        
        with open(destination, "w") as out_file:
            json.dump(payload, out_file, indent=4)
        
        print(f"\nФайл конфигурации сохранен: {destination}")

        if 'mean_error' in data:
            print("\n" + "-" * 50)
            print("ИТОГОВЫЙ ОТЧЕТ")
            print("=" * 50)
            print(f"Тип оснастки: {payload['board']['type'] if payload['board'] else 'unknown'}")
            print(f"Средняя погрешность: {data['mean_error']:.6f}")
            if 'image_size' in data:
                print(f"Разрешение кадров: {data['image_size']}")
            if 'num_images' in data:
                print(f"Всего использовано кадров: {data['num_images']}")
            print("=" * 50)
            
            error_val = data['mean_error']
            if error_val < 0.1:
                print("✓ Отличный результат. Погрешность минимальна.")
            elif error_val < 0.3:
                print("✓ Хороший результат. Калибровка выполнена корректно.")
            elif error_val < 0.5:
                print("⚠ Удовлетворительно. Рекомендуется обновить пул снимков.")
            else:
                print("✗ Неудовлетворительно. Требуется повторить процедуру калибровки.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Калибровка оптических камер (Шахматы / Круги)')
    parser.add_argument('--source', '-s', required=True, 
                        help='Индекс камеры, видеофайл или директория со снимками')
    parser.add_argument('--source_type', '-t', default='rgb', 
                        help='Тип сенсора (по умолчанию: rgb)')
    parser.add_argument('--board_type', '-b', default='chess', 
                        help='Тип калибровочной сетки: chess или circle')
    parser.add_argument('--save_path', default='./calibration_results/', 
                        help='Каталог для записи JSON результатов')
    parser.add_argument('--save_images', default='./calibration_images/', 
                        help='Каталог для сохранения отладочных изображений')
    parser.add_argument('--all_frames', '-a', action='store_true', 
                        help='Пакетный анализ всех кадров видеопотока')
    
    parser.add_argument('--pattern_width', type=int, default=9,
                        help='Количество внутренних углов по горизонтали')
    parser.add_argument('--pattern_height', type=int, default=6,
                        help='Количество внутренних углов по вертикали')
    parser.add_argument('--square_size', type=float, default=0.025,
                        help='Размер стороны квадрата в метрах')

    parser.add_argument('--circle_pattern_width', type=int, default=4,
                        help='Количество кругов по горизонтали')
    parser.add_argument('--circle_pattern_height', type=int, default=11,
                        help='Количество кругов по вертикали')
    parser.add_argument('--circle_diameter', type=float, default=0.015,
                        help='Диаметр круга в метрах')
    parser.add_argument('--circle_spacing', type=float, default=0.02,
                        help='Шаг сетки кругов в метрах')
    
    args = parser.parse_args()
    
    circle_config = {
        'pattern_size': (args.circle_pattern_width, args.circle_pattern_height),
        'circle_diameter': args.circle_diameter,
        'circle_spacing': args.circle_spacing
    } if args.board_type.lower() == 'circle' else None
    
    calibrator = Calibration(
        args.source, 
        args.source_type, 
        args.board_type, 
        args.save_images, 
        args.all_frames,
        pattern_size=(args.pattern_width, args.pattern_height),
        square_size=args.square_size,
        circle_params=circle_config
    )
    
    output_data = calibrator.calibrate()
    calibrator.save(args.save_path, output_data)
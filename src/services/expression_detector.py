#!/usr/bin/env python3
"""
สคริปต์ทดสอบการตรวจจับการยิ้มและกระพริบตาด้วย dlib (แม่นยำกว่า)
"""

import cv2
import numpy as np
import dlib
from scipy.spatial import distance as dist
from collections import deque
import time
import math

class DlibFacialExpressionDetector:
    def __init__(self, predictor_path="models/shape_predictor_68_face_landmarks.dat"):
        # dlib face detector and landmark predictor
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)
        
        # Eye landmarks (dlib 68 points)
        # Left eye: 36-41, Right eye: 42-47
        self.LEFT_EYE_INDICES = list(range(36, 42))
        self.RIGHT_EYE_INDICES = list(range(42, 48))
        
        # Mouth landmarks (dlib 68 points)
        # Inner mouth: 60-67, Outer mouth: 48-59
        self.MOUTH_OUTER_INDICES = list(range(48, 60))
        self.MOUTH_INNER_INDICES = list(range(60, 68))
        
        # Blink detection - ค่าจริงจากการทดสอบ (EAR ตาเปิด≈0.25-0.35, ตาปิด≈0.09-0.15)
        self.blink_counter = 0
        self.total_blinks = 0  # เริ่มต้นเป็น 0
        self.EAR_THRESHOLD = 0.20  # threshold ที่เหมาะสม (ต่ำกว่านี้ = ปิดตา)
        self.CONSECUTIVE_FRAMES = 2  # ใช้ 2 frames เพื่อความแม่นยำ
        self.last_blink_time = 0
        self.min_blink_interval = 0.2  # 0.2 วินาที
        
        # เก็บประวัติ
        self.ear_history = deque(maxlen=100)
        self.mar_history = deque(maxlen=100)
        self.ear_baseline = None
        self.mar_baseline = None
        
        # ไม่ใช้ stability check แล้ว
        
        # Smile detection
        self.smile_counter = 0
        self.smile_threshold = 0.4
        self.smile_frames_needed = 3
        self.last_smile_time = 0
        self.min_smile_interval = 0.5
        
        # Quality control
        self.face_quality_score = 0
        
    def shape_to_np(self, shape):
        """Convert dlib shape to numpy array"""
        coords = np.zeros((68, 2), dtype=int)
        for i in range(68):
            coords[i] = (shape.part(i).x, shape.part(i).y)
        return coords
    
    def calculate_ear(self, eye_landmarks):
        """Calculate Eye Aspect Ratio for blink detection"""
        try:
            if len(eye_landmarks) < 6:
                return 0.0
            
            # Vertical eye landmarks
            A = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
            B = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
            
            # Horizontal eye landmark
            C = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
            
            # Calculate EAR
            if C > 0:
                ear = (A + B) / (2.0 * C)
                # Debug: แสดงค่า EAR ทุก 60 frames เพื่อตรวจสอบ
                if hasattr(self, 'ear_history') and len(self.ear_history) % 60 == 0:
                    print(f"📏 EAR Components: A={A:.2f}, B={B:.2f}, C={C:.2f}, EAR={ear:.3f}")
                return ear
            return 0.0
        except Exception as e:
            print(f"EAR calculation error: {e}")
            return 0.0
    
    def calculate_mar(self, mouth_landmarks):
        """Calculate Mouth Aspect Ratio for smile detection"""
        try:
            if len(mouth_landmarks) < 12:
                return 0.0
            
            # Vertical distances (mouth height)
            A = dist.euclidean(mouth_landmarks[2], mouth_landmarks[10])  # top to bottom center
            B = dist.euclidean(mouth_landmarks[4], mouth_landmarks[8])   # top to bottom
            
            # Horizontal distance (mouth width)
            C = dist.euclidean(mouth_landmarks[0], mouth_landmarks[6])  # left to right
            
            # MAR = average vertical distance / horizontal distance
            if C > 0:
                mar = (A + B) / (2.0 * C)
                return mar
            return 0.0
        except Exception as e:
            print(f"MAR calculation error: {e}")
            return 0.0
    
    def calculate_face_quality(self, face_rect, frame_shape):
        """คำนวณคุณภาพของใบหน้าที่ตรวจจับได้"""
        try:
            if face_rect is None:
                return 0.0
            
            # ตรวจสอบขนาดของใบหน้า
            face_width = face_rect.width()
            face_height = face_rect.height()
            
            # ตรวจสอบตำแหน่งของใบหน้า
            frame_width = frame_shape[1]
            frame_height = frame_shape[0]
            
            # คำนวณคะแนนคุณภาพ
            size_score = min(1.0, (face_width * face_height) / (frame_width * frame_height * 0.5))
            position_score = 1.0
            
            # ตรวจสอบว่าใบหน้าอยู่ใกล้กรอบเกินไป
            if face_rect.left() < 10 or face_rect.right() > frame_width - 10:
                position_score *= 0.5
            if face_rect.top() < 10 or face_rect.bottom() > frame_height - 10:
                position_score *= 0.5
            
            quality_score = size_score * position_score
            return quality_score
            
        except Exception as e:
            print(f"Face quality calculation error: {e}")
            return 0.0
    
    def calculate_head_pose(self, landmarks):
        """คำนวณมุมของหัว (YAW, PITCH, ROLL)"""
        try:
            if landmarks is None or len(landmarks) < 68:
                return 0.0, 0.0, 0.0
            
            # ใช้จุดสำคัญของใบหน้า
            # Nose tip (30), Chin (8), Left eye (36), Right eye (45)
            nose_tip = landmarks[30]
            chin = landmarks[8]
            left_eye = landmarks[36]
            right_eye = landmarks[45]
            
            # คำนวณ YAW (หันซ้าย-ขวา)
            eye_center = ((left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2)
            nose_to_eye_center = nose_tip[0] - eye_center[0]
            eye_distance = abs(right_eye[0] - left_eye[0])
            yaw = math.degrees(math.atan2(nose_to_eye_center, eye_distance))
            
            # คำนวณ PITCH (เงย-ก้ม)
            nose_to_chin = nose_tip[1] - chin[1]
            face_height = abs(chin[1] - eye_center[1])
            pitch = math.degrees(math.atan2(nose_to_chin, face_height))
            
            # คำนวณ ROLL (เอียงซ้าย-ขวา)
            eye_vector = (right_eye[0] - left_eye[0], right_eye[1] - left_eye[1])
            roll = math.degrees(math.atan2(eye_vector[1], eye_vector[0]))
            
            return yaw, pitch, roll
            
        except Exception as e:
            print(f"Head pose calculation error: {e}")
            return 0.0, 0.0, 0.0
    
    def update_baseline(self, ear, mar):
        """อัปเดตค่า baseline"""
        # อัปเดต EAR baseline
        if self.ear_baseline is None:
            self.ear_baseline = ear
        else:
            alpha = 0.2
            self.ear_baseline = (1 - alpha) * self.ear_baseline + alpha * ear
        
        # อัปเดต MAR baseline
        if self.mar_baseline is None:
            self.mar_baseline = mar
        else:
            alpha = 0.2
            self.mar_baseline = (1 - alpha) * self.mar_baseline + alpha * mar
    
    def get_adaptive_threshold(self, current_value, baseline, is_lower_better=True):
        """คำนวณ adaptive threshold - ปรับตามค่าจริง (EAR: 0.25-0.35, ปิดตา: 0.09-0.15)"""
        if baseline is None:
            return self.EAR_THRESHOLD if is_lower_better else self.smile_threshold
        
        if is_lower_better:
            # สำหรับ EAR (ต่ำกว่า = กระพริบตา)
            # baseline อยู่ที่ประมาณ 0.25-0.35, threshold ควรอยู่ที่ 75% ของ baseline
            threshold = baseline * 0.75  # 75% ของ baseline (ประมาณ 0.19-0.26)
            return max(threshold, 0.15)  # ไม่ต่ำกว่า 0.15
        else:
            # สำหรับ MAR (สูงกว่า = ยิ้ม)
            threshold = baseline * 1.3  # 130% ของ baseline
            return min(threshold, 0.6)  # ไม่สูงกว่า 0.6
    
    def is_valid_blink(self, current_time):
        """ตรวจสอบว่าการกระพริบตาถูกต้องหรือไม่"""
        return (current_time - self.last_blink_time) >= self.min_blink_interval
    
    def reset_blink_count(self):
        """รีเซ็ตจำนวนการกระพริบตาเป็น 0"""
        self.total_blinks = 0
        self.blink_counter = 0
        self.last_blink_time = 0
        print("🔄 Blink count reset to 0")
    
    def is_valid_smile(self, current_time):
        """ตรวจสอบว่าการยิ้มถูกต้องหรือไม่"""
        return (current_time - self.last_smile_time) >= self.min_smile_interval
    
    
    def process_frame(self, frame):
        """Process frame and return expression data"""
        try:
            current_time = time.time()
            
            # Convert to grayscale for face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces
            faces = self.detector(gray, 0)
            
            expression_data = {
                'face_detected': False,
                'ear': 0.0,
                'total_blinks': 0,  # เริ่มต้นเป็น 0
                'is_blinking': False,
                'mar': 0.0,
                'is_smiling': False,
                'landmarks': None,
                'face_quality': 0.0
            }
            
            if len(faces) > 0:
                # Get the largest face
                face = max(faces, key=lambda rect: rect.width() * rect.height())
                
                # Get facial landmarks
                shape = self.predictor(gray, face)
                landmarks = self.shape_to_np(shape)
                
                # คำนวณคุณภาพใบหน้า
                face_quality = self.calculate_face_quality(face, frame.shape)
                
                # คำนวณมุมของหัว
                yaw, pitch, roll = self.calculate_head_pose(landmarks)
                
                # Get eye landmarks
                left_eye = landmarks[self.LEFT_EYE_INDICES]
                right_eye = landmarks[self.RIGHT_EYE_INDICES]
                
                # Calculate EAR for both eyes
                left_ear = self.calculate_ear(left_eye)
                right_ear = self.calculate_ear(right_eye)
                ear = (left_ear + right_ear) / 2.0
                
                # Get mouth landmarks
                mouth = landmarks[self.MOUTH_OUTER_INDICES]
                
                # Calculate MAR
                mar = self.calculate_mar(mouth)
                
                # เก็บประวัติ
                self.ear_history.append(ear)
                self.mar_history.append(mar)
                
                # อัปเดต baseline
                self.update_baseline(ear, mar)
                
                # คำนวณ adaptive threshold
                adaptive_ear_threshold = self.get_adaptive_threshold(ear, self.ear_baseline, True)
                adaptive_mar_threshold = self.get_adaptive_threshold(mar, self.mar_baseline, False)
                
                # Debug: แสดงค่า EAR และ threshold ทุก 30 frames
                if len(self.ear_history) % 30 == 0:
                    print(f"👁️ EAR={ear:.3f}, Threshold={adaptive_ear_threshold:.3f}, Baseline={self.ear_baseline:.3f if self.ear_baseline else 0.0}, Diff={ear - adaptive_ear_threshold:.3f}")
                
                # Blink detection - วิธีเดิมที่ใช้ได้ดี
                # ตรวจสอบว่า EAR ต่ำกว่า threshold หรือไม่
                if ear < adaptive_ear_threshold:
                    self.blink_counter += 1
                    print(f"🔵 Eye closing: EAR={ear:.3f} < Threshold={adaptive_ear_threshold:.3f}, Counter={self.blink_counter}")
                else:
                    # เมื่อ EAR กลับมาสูงกว่า threshold
                    if self.blink_counter >= self.CONSECUTIVE_FRAMES:
                        # ตรวจสอบว่าผ่านเวลาขั้นต่ำหรือไม่
                        if self.is_valid_blink(current_time):
                            self.total_blinks += 1
                            self.last_blink_time = current_time
                            print(f"✓ Blink detected! Total: {self.total_blinks}, Frames: {self.blink_counter}, EAR: {ear:.3f}")
                        else:
                            print(f"❌ Blink too soon: {current_time - self.last_blink_time:.3f}s < {self.min_blink_interval}s")
                    # รีเซ็ต counter
                    self.blink_counter = 0
                
                # ตั้งค่า is_blinking สำหรับแสดงผล
                is_blinking = ear < adaptive_ear_threshold
                
                # Smile detection
                if mar > adaptive_mar_threshold:
                    self.smile_counter += 1
                else:
                    if self.smile_counter >= self.smile_frames_needed and self.is_valid_smile(current_time):
                        self.last_smile_time = current_time
                        print(f"✓ Smile detected!")
                    self.smile_counter = 0
                
                is_smiling = self.smile_counter >= self.smile_frames_needed
                
                # Update expression data
                expression_data.update({
                    'face_detected': True,
                    'ear': ear,
                    'total_blinks': self.total_blinks,
                    'is_blinking': is_blinking,  # ใช้ตัวแปร is_blinking ที่คำนวณแล้ว
                    'mar': mar,
                    'is_smiling': is_smiling,
                    'landmarks': landmarks,
                    'face_quality': face_quality,
                    'yaw': yaw,
                    'pitch': pitch,
                    'roll': roll,
                    'adaptive_ear_threshold': adaptive_ear_threshold,
                    'adaptive_mar_threshold': adaptive_mar_threshold
                })
            else:
                # ไม่เจอใบหน้า - รีเซ็ตข้อมูลการนับ
                self.reset_blink_count()
                expression_data.update({
                    'face_detected': False,
                    'total_blinks': 0
                })
                
        except Exception as e:
            print(f"Process frame error: {e}")
            expression_data = {
                'face_detected': False,
                'ear': 0.0,
                'total_blinks': 0,  # เริ่มต้นเป็น 0
                'is_blinking': False,
                'mar': 0.0,
                'is_smiling': False,
                'landmarks': None,
                'face_quality': 0.0
            }
        
        return expression_data
    
    def draw_landmarks(self, frame, landmarks, indices, color=(0, 255, 0), thickness=2):
        """Draw specific landmarks on frame"""
        if landmarks is not None:
            for i in indices:
                try:
                    cv2.circle(frame, tuple(landmarks[i]), 2, color, thickness)
                except:
                    pass
        return frame

def test_webcam():
    """Test with webcam"""
    print("=== ระบบตรวจจับการยิ้มและกระพริบตาด้วย dlib (แม่นยำกว่า) ===")
    print("กด 'q' เพื่อออก")
    print("กด 'r' เพื่อรีเซ็ตตัวนับ")
    print("กด 'd' เพื่อแสดง/ซ่อน debug")
    
    try:
        detector = DlibFacialExpressionDetector()
    except Exception as e:
        print(f"❌ ไม่สามารถโหลด dlib model: {e}")
        print("กรุณาตรวจสอบว่าไฟล์ models/shape_predictor_68_face_landmarks.dat มีอยู่")
        return
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ ไม่สามารถเปิด webcam ได้")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    debug_mode = False
    frame_count = 0
    
    print("✅ เริ่มการตรวจจับ...")
    print("💡 เคล็ดลับ: กระพริบตาช้าๆ และยิ้มชัดๆ")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # Process frame
        data = detector.process_frame(frame)
        
            # Display information
        if data['face_detected']:
            # Face quality
            quality_color = (0, 255, 0) if data['face_quality'] > 0.7 else (0, 255, 255) if data['face_quality'] > 0.5 else (0, 0, 255)
            cv2.putText(frame, f"Quality (Q): {data['face_quality']:.2f}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, quality_color, 2)
            
            # Blink info
            blink_color = (0, 255, 255) if data['is_blinking'] else (255, 255, 255)
            cv2.putText(frame, f"EAR: {data['ear']:.3f} [Threshold: {data.get('adaptive_ear_threshold', 0):.3f}]", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, blink_color, 1)
            cv2.putText(frame, f"Blinks: {data['total_blinks']}", (10, 85), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame, f"Blinking: {'YES' if data['is_blinking'] else 'NO'}", (10, 110), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, blink_color, 2)
            
            # Smile info
            smile_color = (0, 255, 0) if data['is_smiling'] else (255, 255, 255)
            cv2.putText(frame, f"MAR: {data['mar']:.3f} [Threshold: {data.get('adaptive_mar_threshold', 0):.3f}]", (10, 135), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, smile_color, 1)
            cv2.putText(frame, f"Smiling: {'YES' if data['is_smiling'] else 'NO'}", (10, 160), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, smile_color, 2)
            
            # Head pose info
            cv2.putText(frame, f"YAW (หันซ้าย-ขวา): {data.get('yaw', 0):.1f}°", (10, 185), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(frame, f"PITCH (เงย-ก้ม): {data.get('pitch', 0):.1f}°", (10, 205), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cv2.putText(frame, f"ROLL (เอียง): {data.get('roll', 0):.1f}°", (10, 225), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            
            # Baseline info
            if detector.ear_baseline is not None and detector.mar_baseline is not None:
                cv2.putText(frame, f"EAR Baseline: {detector.ear_baseline:.3f}", (10, 245), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                cv2.putText(frame, f"MAR Baseline: {detector.mar_baseline:.3f}", (10, 265), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            # Draw landmarks
            frame = detector.draw_landmarks(frame, data['landmarks'], detector.LEFT_EYE_INDICES, (255, 0, 0))
            frame = detector.draw_landmarks(frame, data['landmarks'], detector.RIGHT_EYE_INDICES, (255, 0, 0))
            frame = detector.draw_landmarks(frame, data['landmarks'], detector.MOUTH_OUTER_INDICES, (0, 0, 255))
            
            # Debug info
            if debug_mode:
                cv2.putText(frame, f"Frame: {frame_count}", (10, 180), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                cv2.putText(frame, f"Blink Counter: {detector.blink_counter}", (10, 200), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                cv2.putText(frame, f"EAR Threshold: {data.get('adaptive_ear_threshold', 0):.3f}", (10, 220), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                cv2.putText(frame, f"MAR Threshold: {data.get('adaptive_mar_threshold', 0):.3f}", (10, 240), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        else:
            cv2.putText(frame, "No face detected", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Show status
        debug_status = "DEBUG ON" if debug_mode else "DEBUG OFF"
        cv2.putText(frame, debug_status, (frame.shape[1] - 120, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        cv2.imshow("dlib Facial Expression Detection", frame)
        
        # Handle keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            detector.blink_counter = 0
            detector.total_blinks = 0
            detector.smile_counter = 0
            detector.ear_baseline = None
            detector.mar_baseline = None
            detector.ear_history.clear()
            detector.mar_history.clear()
            print("🔄 รีเซ็ตแล้ว")
        elif key == ord('d'):
            debug_mode = not debug_mode
            print(f"🔍 Debug: {'ON' if debug_mode else 'OFF'}")
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ เสร็จสิ้น - การกระพริบตา: {detector.total_blinks} ครั้ง")

if __name__ == "__main__":
    test_webcam()

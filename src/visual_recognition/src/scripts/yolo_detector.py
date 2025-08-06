#!/usr/bin/env python3
import rospy
import cv2
import torch
import numpy as np
from sensor_msgs.msg import Image
from geometry_msgs.msg import Pose
from cv_bridge import CvBridge
from yolo_detection.srv import YoloDetect, YoloDetectResponse

class YoloDetector:
    def __init__(self):
        # 加载参数
        model_path = rospy.get_param("~model_path", "models/best.pt")
        self.conf_thres = rospy.get_param("~confidence_threshold", 0.5)
        self.camera_name = rospy.get_param("~camera_name", "hand_camera")  # 默认使用手部相机
        
        # 加载相机参数
        self.load_camera_params()
        
        # 加载YOLOv5模型
        self.model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_path)
        self.model.conf = self.conf_thres
        rospy.loginfo(f"Loaded YOLOv5 model from {model_path}")
        
        # 创建服务
        self.service = rospy.Service('/yolo_detect', YoloDetect, self.handle_detect)
        rospy.loginfo("YOLO detection service ready")
        
        # 图像转换工具
        self.bridge = CvBridge()

    def load_camera_params(self):
        """加载相机参数"""
        # 从参数服务器获取所有相机参数
        camera_params = rospy.get_param("/camera_params", {})
        
        # 检查指定相机是否存在
        if self.camera_name not in camera_params:
            rospy.logwarn(f"Camera {self.camera_name} not found in params. Using default hand_camera.")
            self.camera_name = "hand_camera"
        
        # 提取参数
        params = camera_params[self.camera_name]
        self.camera_matrix = np.array(params["camera_matrix"]).reshape(3, 3)
        self.dist_coeffs = np.array(params["distortion_coefficients"])
        self.image_width = params["image_width"]
        self.image_height = params["image_height"]
        
        rospy.loginfo(f"Loaded camera parameters for {self.camera_name}:")
        rospy.loginfo(f"  Image size: {self.image_width}x{self.image_height}")
        rospy.loginfo(f"  Camera matrix:\n{self.camera_matrix}")
        rospy.loginfo(f"  Distortion coefficients: {self.dist_coeffs}")

    def handle_detect(self, req):
        rospy.loginfo(f"Received detection request for: {req.target_class} using {self.camera_name}")
        response = YoloDetectResponse()
        response.success = False
        
        try:
            # 获取最新图像
            if self.camera_name == "hand_camera":
                topic = "/hand_camera/image_raw"
            elif self.camera_name == "head_camera":
                topic = "/head_camera/image_raw"
            else:  # base_camera
                topic = "/base_camera/image_raw"
                
            image_msg = rospy.wait_for_message(topic, Image, timeout=2.0)
            cv_image = self.bridge.imgmsg_to_cv2(image_msg, "bgr8")
            
            # 执行检测
            results = self.model(cv_image)
            detections = results.pandas().xyxy[0]
            
            # 筛选指定类别的检测结果
            target_detections = detections[detections['name'] == req.target_class]
            
            if not target_detections.empty:
                response.success = True
                for _, det in target_detections.iterrows():
                    if det['confidence'] >= self.conf_thres:
                        # 计算物块位姿
                        pose = self.calculate_pose(cv_image, det)
                        if pose is not None:
                            response.poses.append(pose)
                            response.confidences.append(det['confidence'])
            
            rospy.loginfo(f"Detected {len(response.poses)} {req.target_class} objects")
            
        except Exception as e:
            rospy.logerr(f"Detection error: {str(e)}")
        
        return response

    def calculate_pose(self, image, detection):
        """使用PnP算法计算物块位姿"""
        try:
            # 提取物块区域（基于黑色边框）
            xmin, ymin, xmax, ymax = detection[['xmin','ymin','xmax','ymax']].astype(int)
            roi = image[ymin:ymax, xmin:xmax]
            
            # 预处理图像
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
            # 自适应直方图均衡化（增强光照鲁棒性）
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            gray = clahe.apply(gray)
            
            # 检测角点（使用光学定位点）
            corners = cv2.goodFeaturesToTrack(gray, maxCorners=4, qualityLevel=0.01, minDistance=10)
            
            if corners is None or len(corners) < 4:
                rospy.logwarn("Not enough corners detected")
                return None
                
            # 排序角点（左上，右上，右下，左下）
            corners = corners.reshape(-1, 2)
            center = np.mean(corners, axis=0)
            sorted_corners = sorted(corners, key=lambda p: np.arctan2(p[1]-center[1], p[0]-center[0]))
            
            # PnP位姿估计
            object_points = np.array([
                [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]
            ], dtype=np.float32) * 0.0175  # 17.5mm半边长 (35mm/2)
            
            # 转换为图像坐标系（考虑ROI偏移）
            image_points = sorted_corners + np.array([xmin, ymin])
            
            # 解算位姿
            success, rvec, tvec = cv2.solvePnP(
                object_points, 
                image_points.astype(np.float32),
                self.camera_matrix, 
                self.dist_coeffs
            )
            
            if not success:
                rospy.logwarn("PnP solution failed")
                return None
                
            # 转换为ROS位姿
            pose = Pose()
            pose.position.x = tvec[0][0]
            pose.position.y = tvec[1][0]
            pose.position.z = tvec[2][0]
            
            # 转换为旋转矩阵并提取四元数
            rotation_matrix = cv2.Rodrigues(rvec)[0]
            pose.orientation = self.rotation_matrix_to_quaternion(rotation_matrix)
            
            return pose
            
        except Exception as e:
            rospy.logerr(f"Pose estimation error: {str(e)}")
            return None

    def rotation_matrix_to_quaternion(self, R):
        """将旋转矩阵转换为四元数 (使用更精确的算法)"""
        q = np.zeros(4)
        tr = np.trace(R)
        
        if tr > 0:
            S = np.sqrt(tr + 1.0) * 2
            q[0] = 0.25 * S
            q[1] = (R[2, 1] - R[1, 2]) / S
            q[2] = (R[0, 2] - R[2, 0]) / S
            q[3] = (R[1, 0] - R[0, 1]) / S
        elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            q[0] = (R[2, 1] - R[1, 2]) / S
            q[1] = 0.25 * S
            q[2] = (R[0, 1] + R[1, 0]) / S
            q[3] = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            q[0] = (R[0, 2] - R[2, 0]) / S
            q[1] = (R[0, 1] + R[1, 0]) / S
            q[2] = 0.25 * S
            q[3] = (R[1, 2] + R[2, 1]) / S
        else:
            S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            q[0] = (R[1, 0] - R[0, 1]) / S
            q[1] = (R[0, 2] + R[2, 0]) / S
            q[2] = (R[1, 2] + R[2, 1]) / S
            q[3] = 0.25 * S
        
        # 转换为geometry_msgs/Quaternion
        from geometry_msgs.msg import Quaternion
        quat = Quaternion()
        quat.x = q[1]
        quat.y = q[2]
        quat.z = q[3]
        quat.w = q[0]
        
        return quat

if __name__ == "__main__":
    rospy.init_node('yolo_detector')
    detector = YoloDetector()
    rospy.spin()

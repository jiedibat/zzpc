#! /home/lyh/anaconda3/envs/pytorch1.6/bin/python3.8
# -*- conding:utf-8 -*-
import rospy
import numpy as np
import tf
from geometry_msgs.msg import TransformStamped
from visual_recognition.msg import recognition_results
from sensor_msgs.msg import CameraInfo
from ar_track_alvar_msgs.msg import AlvarMarkers
from visual_recognition.srv import *
from arm_controller.srv import *
from std_srvs.srv import SetBoolRequest,SetBool

class Visual_grab():

    def __init__(self):
        rospy.init_node('grab_node')
        # 目标位置初始化
        self.target_z = 0
        self.target_x = 0
        self.target_y = 0
        self.depth = 0
        # 获取相机内参
        cam_info = rospy.wait_for_message('/usb_cam/camera_info', CameraInfo)
        self.cam_matrix = cam_info.K
        # 设置tf频率
        self.rate = rospy.Rate(10.0)
        # 设置tf监听器
        self.br = tf.TransformBroadcaster()
        rospy.wait_for_service('goto_position')
        self.listener = tf.TransformListener() #tf监听
        self.br = tf.TransformBroadcaster() #tf发布
        # 创建服务控制机器人抓取
        rospy.Service('grab', target_grab, self.grab_callback)

        # 等待tf变换
        self.listener.waitForTransform("/end", "/robot", rospy.Time(0), rospy.Duration(10.0))
        # 订阅yolo识别结果
        rospy.Subscriber('yolo/results', recognition_results, self.yolo_callback)
        rospy.spin()


    def listener_tf(self,child,parent,time=rospy.Time(0)):
        """监听tf"""
        try:
            # 等待变换
            self.rate.sleep()     
            self.listener.waitForTransform(child, parent, time, rospy.Duration(10.0))
            (trans, rot) = self.listener.lookupTransform(child, parent, time)
            tf_trans = TransformStamped().transform.translation
            tf_trans.x = trans[0]
            tf_trans.y = trans[1]
            tf_trans.z = trans[2]
            tf_rot = TransformStamped().transform.rotation
            tf_rot.x = rot[0]
            tf_rot.y = rot[1]
            tf_rot.z = rot[2]
            tf_rot.w = rot[3]
            return tf_trans,tf_rot
        except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
            print("did not find the  tf "+parent + "and" + child)

    def grab_callback(self,req):
        name = req.class_name
        grab_client = rospy.ServiceProxy('goto_position', move)
        pump_client = rospy.ServiceProxy('pump', SetBool)


        # 检测位置
        grab_msg = moveRequest()
        grab_msg.pose.position.x = 180
        grab_msg.pose.position.y = 0
        grab_msg.pose.position.z = 180
        grab_client.call(grab_msg)      

        self.listener_tf(name,'robot')

        # 获取目标
        target_pos,tf_q = self.listener_tf("robot",name)

        grab_msg = moveRequest()
        grab_msg.pose.position.x = target_pos.x*1000
        grab_msg.pose.position.y = target_pos.y*1000
        grab_msg.pose.position.z = target_pos.z*1000

        print(grab_msg)
        grab_client.call(grab_msg)
        pump_client.call(SetBoolRequest(True))

        grab_msg = moveRequest()
        grab_msg.pose.position.x = 180
        grab_msg.pose.position.y = 0
        grab_msg.pose.position.z = 180
        grab_client.call(grab_msg) 

        grab_msg = moveRequest()
        # grab_msg.pose.position.x = 250
        # grab_msg.pose.position.y = 69
        # grab_msg.pose.position.z = 38
        
        grab_msg.pose.position = req.pose.position
        goto_result = grab_client.call(req.pose)
        # 位置无法到达
        if not goto_result.success:
            pump_client.call(SetBoolRequest(False))
            return target_grabResponse(False)
        pump_client.call(SetBoolRequest(False))


        grab_msg = moveRequest()
        grab_msg.pose.position.x = 180
        grab_msg.pose.position.y = 0
        grab_msg.pose.position.z = 180 
        grab_client.call(grab_msg) 
        return target_grabResponse(True)
            

    def transform(self):
        """发布目标的位置tf"""
        yolo_results = rospy.wait_for_message('/yolo/results', recognition_results)
        for result in yolo_results.results:
            x_min = result.xmin
            y_min = result.ymin
            x_max = result.xmax
            y_max = result.ymax
            center_x = x_min+(x_max-x_min)/2
            center_y = y_min+(y_max-y_min)/2
            self.get_depth()
            K = np.array(self.cam_matrix).reshape(3, 3)
            K_inv = np.linalg.inv(K)
            target = K_inv.dot(np.array([center_x, center_y, 1.])).dot(self.depth)
            self.target_x = target[0]
            self.target_y = target[1]
            self.target_z = target[2]
            self.br.sendTransform((self.target_x, self.target_y, self.target_z),
                                  tf.transformations.quaternion_from_euler(0,0,0),
                                  rospy.Time.now(),result.class_name,'hand_cam/usb_cam')

    def get_depth(self):
        """获取深度"""
        markers_pose = rospy.wait_for_message('/ar_pose_marker', AlvarMarkers)
        for marker in markers_pose.markers:
            if marker.id == 10:
                self.depth = marker.pose.pose.position.z
                return True

    def yolo_callback(self, yolo_results):
        # 发布tf
        for result in yolo_results.results:
            x_min = result.xmin
            y_min = result.ymin
            x_max = result.xmax
            y_max = result.ymax
            center_x = x_min+(x_max-x_min)/2
            center_y = y_min+(y_max-y_min)/2
            self.get_depth()
            K = np.array(self.cam_matrix).reshape(3, 3)
            K_inv = np.linalg.inv(K)
            target = K_inv.dot(np.array([center_x, center_y, 1.])).dot(self.depth)
            self.target_x = target[0]
            self.target_y = target[1]
            self.target_z = target[2]
            self.br.sendTransform((self.target_x, self.target_y, self.target_z),
                                  tf.transformations.quaternion_from_euler(0,0,0),
                                  rospy.Time.now(),result.class_name,'hand_cam/usb_cam')


if __name__ == "__main__":
    vg = Visual_grab()
    





















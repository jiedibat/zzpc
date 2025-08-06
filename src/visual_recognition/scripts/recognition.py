#! /home/lyh/anaconda3/envs/pytorch1.6/bin/python3.8
import torch
import numpy as np
import os
import cv2 as cv
import rospy
from arm_controller.msg import control
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from visual_recognition.msg import yolo_results, recognition_results

class Visual_recognition():
    def __init__(self):
        rospy.init_node('visual_recognition')
        # 获取yolo目录路径
        yolo_path = rospy.get_param('~yolov_path', '')
        # 获取权重文件位置
        weight_path = rospy.get_param('~weight_path', '')
        # 获取置信度参数
        conf = rospy.get_param('~conf', '')

        # 初始化模型
        self.model = torch.hub.load(yolo_path, 'custom', path=weight_path, source='local')
        self.model.conf = conf
        # 设置随机颜色区分目标
        self.color = [list(np.random.choice(range(256), size=3)) for i in range(len(self.model.names))]
        # 初始化订阅节点
        rospy.Subscriber('/usb_cam/image_raw',Image,self.image_callback)
        # 初始化发布节点
        self.pub_image = rospy.Publisher('/yolo/image', Image, queue_size=10)
        self.pub_data = rospy.Publisher('/yolo/results', recognition_results, queue_size=10)
        
        self.image_pub = Image()

    
    def image_callback(self,frame):
        bridgr = CvBridge()
        # 将消息转为rgb uint8
        img = bridgr.imgmsg_to_cv2(frame,'rgb8')
        # 预测结果(输入图像格式为rgb)
        results = self.model(img)
        # 绘制框图，并发布图像
        img = self.box_selection(results.pandas().xyxy[0].values, img)
        image_pub = Image()
        image_pub = bridgr.cv2_to_imgmsg(img, 'bgr8')
        self.pub_image.publish(image_pub)

    def box_selection(self, datas, image):
        # 转换为opencv图像格式bgr
        image = cv.cvtColor(image, cv.COLOR_RGB2BGR)
        pub_yolo_data = recognition_results()
        pub_yolo_data = []
        # 遍历数据
        for data in datas:
            # 发布数据
            yolo_data = yolo_results()
            yolo_data.class_id = data[-2]
            yolo_data.class_name = data[-1]
            yolo_data.xmin = data[0]
            yolo_data.ymin = data[1]
            yolo_data.xmax = data[2]
            yolo_data.ymax = data[3]
            yolo_data.conf = data[-3]
            pub_yolo_data.append(yolo_data)

            color = self.color[data[-2]]

            # 绘制选择框
            cv.rectangle(image,(int(data[0]),int(data[1]-3)),
                         (int(data[2]),int(data[3])),
                         (int(color[0]), int(color[1]), int(color[2])),
                         4)
            # 显示类别名
            cv.putText(image, data[-1],
                       (int(data[0]),int(data[1]) - 6),
                       cv.FONT_HERSHEY_SIMPLEX,0.6,(int(color[0]), int(color[1]), int(color[2])),1,cv.LINE_AA)
            # 绘制概率
            cv.putText(image, str(int(data[-3]*100)/100),
                       (int(data[0]),int(data[3])),
                       cv.FONT_HERSHEY_SIMPLEX,0.6, (int(color[0]), int(color[1]), int(color[2])),1,cv.LINE_AA)
            
            cv.circle(image, (int(data[0]+(data[2]-data[0])/2),int(data[1]+(data[3]-data[1])/2)), 2, (int(color[0]), int(color[1]), int(color[2])), 2)

        self.pub_data.publish(pub_yolo_data)

        # cv.imshow('image',cv.cvtColor(image, cv.COLOR_RGB2BGR))
        # cv.waitKey(3)
        return image
        

if __name__ == "__main__":
    vr = Visual_recognition()
    rospy.spin()
    # cv.destroyAllWindows()
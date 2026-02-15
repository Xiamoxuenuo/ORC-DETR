import warnings
warnings.filterwarnings('ignore')
from ultralytics import RTDETR

# onnx onnxsim onnxruntime onnxruntime-gpu

# 导出参数官方详解链接：https://docs.ultralytics.com/modes/export/#usage-examples

if __name__ == '__main__':
    # model = RTDETR('runs/obb-r18-1000/train/rtdetr-r18-ContextGuided-AADA-rotate-obb/weights/best.pt')
    # model.export(format='onnx', 
    #              half=True,
    #              simplify=True)
    model = RTDETR('runs/train/china-motorbick-yolov11s-640-exp/weights/best.pt')
    model.export(format='onnx', 
                #  half=True,
                 nms=True,
                 conf=0.5,
                 iou=0.3,
                 simplify=True)
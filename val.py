import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('runs/obb-r18-1000/train/rtdetr-r18-ContextGuided-AADA-rotate-obb/weights/best.pt')
    model.val(data='dataset/data-obb.yaml',
              cache=False,
              split='val',
              imgsz=640,
              batch=1,
            #   save_json=True, # if you need to cal coco metrice
              project='runs/obb-r18-1000/val',
              save_json=True,
              name='rtdetr-r18-ContextGuided-AADA-rotate-obb-bs1',
              )
    
    # model.val(data='dataset/data-obb.yaml',
    #           split='val',
    #           imgsz=640,
    #           batch=16,
    #         #   save_json=True, # if you need to cal coco metrice
    #           project='runs/obb/val',
    #           save_json=True,
    #           name='yolov11m-obb-640-exp',
    #           )
    # model = YOLO('runs/train/china-motorbike-yolov5m-640-exp/weights/best.pt')
    # model.val(data='dataset/data.yaml',
    #           cache=False,
    #           split='test',
    #           imgsz=640,
    #           iou=0.3,
    #           batch=1,
    #         #   save_json=True, # if you need to cal coco metrice
    #           project='runs/val',
    #           save_json=True,
    #           name='china-motorbick-yolov5m-640-exp-bs1',
    #           )
    # model = YOLO('runs/obb-r18-1000/train/rtdetr-r18-SALA2-obb/weights/best.pt')
    # model.val(data='dataset/data-obb.yaml',
    #           cache=False,
    #           split='val',
    #           imgsz=640,
    #           iou=0.3,
    #           batch=16,
    #         #   save_json=True, # if you need to cal coco metrice
    #           project='runs/obb-r18-1000/val',
    #           save_json=True,
    #           name='rtdetr-r18-SALA2-obb',
    #           )
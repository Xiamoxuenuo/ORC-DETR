import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # model = YOLO('runs/obb-r18-1000/train/rtdetr-r18-ContextGuided-AADA-rotate-obb/weights/best.pt') # select your model.pt path
    # model.predict(source='dataset/crack-rotated-dataset-1000/split_dataset/images/heatmap',
    #               conf=0.3,
    #               project='runs/detect',
    #               name='rtdetr-r18-ContextGuided-AADA-rotate-obb',
    #               save=True,
    #               # show_labels=False,
    #               visualize=True # visualize model features maps
    #               )
    
    # model = YOLO('runs/china-drone/train/china-motorbick-yolov9m-640-exp/weights/best.pt') # select your model.pt path
    # model.predict(source='dataset/china-drone-images/test',
    #               conf=0.25,
    #               project='runs/detect',
    #               name='china-motorbick-yolov9m-640-exp',
    #               save=True,
    #               # show_labels=False,
    #             #   visualize=True # visualize model features maps
    #               )
    model = YOLO('runs/train/china-motorbick-yolov11m-640-exp/weights/best.pt') # select your model.pt path
    model.predict(source='dataset/images/test',
                  conf=0.25,
                  project='runs/detect',
                  name='china-motorbick-yolov11m-640-exp',
                  save_txt=True,
                  save_conf=True,
                #   save=True,
                  # show_labels=False,
                #   visualize=True # visualize model features maps
                  )
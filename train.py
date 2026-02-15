import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    # model = YOLO('ultralytics/cfg/models/11/yolo11m-obb.yaml')
    # model.train(data='dataset/data-obb.yaml',
    #             cache=False,
    #             imgsz=640,
    #             epochs=200,
    #             batch=8,
    #             workers=8,
    #             device='0',
    #             # resume='', # last.pt path
    #             project='runs/obb-r18-1000/train',
    #             name='yolov11m-obb-640-exp',
    #             )
    
    # model = YOLO('ultralytics/cfg/models/v8/yolov8m-obb.yaml')
    # model.train(data='dataset/data-obb.yaml',
    #             cache=False,
    #             imgsz=640,
    #             epochs=200,
    #             batch=8,
    #             workers=8,
    #             device='0',
    #             # resume='', # last.pt path
    #             project='runs/obb-r18-1000/train',
    #             name='yolov8m-obb-640-exp',
    #             )
    
    # model = YOLO('ultralytics/cfg/models/v5/yolov5m.yaml')
    # model.train(data='dataset/data.yaml',
    #             cache=False,
    #             imgsz=640,
    #             epochs=200,
    #             batch=16,
    #             workers=8,
    #             device='0',
    #             # resume='', # last.pt path
    #             project='runs/train',
    #             name='china-motorbike-yolov5m-640-exp',
    #             )
    
    # Load a model
    # model = YOLO("ultralytics/cfg/models/v10/yolov10m.yaml")
    # model = YOLO("yolo11s-obb.yaml")  # build a new model from YAML
    # model = YOLO("ultralytics/cfg/models/rt-detr/rtdetr-obb.yaml")  # build a new model from YAML
    # model = YOLO("ultralytics/cfg/models/rt-detr/rtdetr-obb-LPE.yaml")  # build a new model from YAML
    # model = YOLO("ultralytics/cfg/models/rt-detr/rtdetr-r18-LPE-obb.yaml")  # build a new model from YAML
    # model = YOLO("ultralytics/cfg/models/rt-detr/rtdetr-r18-ContextGuided-obb.yaml")  # build a new model from YAML
    model = YOLO("ultralytics/cfg/models/rt-detr/rtdetr-r18-obb.yaml")  # build a new model from YAML
    # model = YOLO("ultralytics/cfg/models/rt-detr/rtdetr-r18-AADA-obb.yaml")  # build a new model from YAML
    results = model.train(data="dataset/data-obb.yaml",
                          cache=False,
                          batch=8,
                          workers=8,
                          device='0',
                          project='runs/obb-r18-1000/train',
                          name='rtdetr-r18-obb',
                        #   multi_scale=True,
                          epochs=400,
                          imgsz=640)    # Train the model
    # results = model.train(data="dataset/data.yaml",
    #                   cache=False,
    #                   batch=16,
    #                   workers=8,
    #                   device='0',
    #                   project='runs/china-drone/train',
    #                   name='china-motorbike-yolov10m-640-exp',
    #                   epochs=200,
    #                   imgsz=640)
    # results = model.train(data="dataset/data-obb.yaml",
    #                       cache=False,
    #                       batch=16,
    #                       workers=8,
    #                       device='0',
    #                       project='runs/obb-r18-1000/train',
    #                       name='rtdetr-r18-obb-csl-rectangle',
    #                     #   multi_scale=True,
    #                       epochs=400,
    #                       imgsz=640)
    
    # results = model.train(data="dataset/data-obb.yaml",
    #                   cache=False,
    #                   batch=16,
    #                   workers=8,
    #                   device='0',
    #                   project='runs/obb-r18-1000/train',
    #                   name='rtdetr-r18-SALA2-obb',
    #                 #   multi_scale=True,
    #                   epochs=400,
    #                   imgsz=640)
    
    # results = model.train(data="dataset/data-obb.yaml",
    #                       cache=False,
    #                       batch=16,
    #                       workers=8,
    #                       device='0',
    #                       project='runs/obb/train',
    #                       name='rtdetr-LPE-obb-csl-640-exp',
    #                       epochs=300,
    #                       imgsz=640)
    
    # results = model.train(data="dataset/data-obb-aug.yaml",
    #                       cache=False,
    #                       batch=16,
    #                       workers=8,
    #                       device='0',
    #                       project='runs/obb-r18-1000/train',
    #                       name='rtdetr-r18-ContextGuided-obb-csl-sharp-640-exp',
    #                       epochs=400,
    #                       imgsz=640)
    
    
    # results = model.train(data="dataset/data-obb-dota.yaml",
    #                      cache=False,
    #                      batch=8,
    #                      workers=8,
    #                      device='0',
    #                      project='runs/obb-dota/train',
    #                      name='rtdetr-obb-640-exp',
    #                      epochs=100,
    #                      imgsz=640)
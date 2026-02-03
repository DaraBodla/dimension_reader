from ultralytics import YOLO

model = YOLO('yolov8s.pt')

model.train(
    data='my_dataset/data.yaml', 
    epochs=100,                
    imgsz=640,                 
    batch=8,                   
    name='dimension-detector'
)

metrics = model.val()
print(metrics)


from ultralytics import YOLO
import os

# Load the model
model = YOLO('yolov8s.pt')
train_epochs = 20

# If the images are not found, point ultralytics to the folder that contains yolo_dataset:
# yolo settings datasets_dir="path/to/this/folder"

# Training
results = model.train(data=os.path.join('.',  'data.yaml'),
                      epochs=train_epochs,
                      warmup_epochs=int(train_epochs*0.05),
                      batch=32,
                      imgsz=320, #default 640
                      save_period=10,
                      workers=3,
                      name='yolo8s',
                      seed=1337,
                      cos_lr=True,
                      mosaic=0.0,                 
)
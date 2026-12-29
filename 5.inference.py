from ultralytics import YOLO
import os, cv2

class_dict = {
    0: 'Longitudinal Crack',
    1: 'Transverse Crack',
    2: 'Alligator Crack',
    3: 'Potholes'
}

colors = [(255,0,0) , # blue for Longitudinal Crack
          (0,255,0) , # green for Transverse Crack
          (0,0,255) , # red for Alligator Crack
          (0,0,0) # black for Potholes
]


# Get the image to inference
impg_path = os.path.join('.', 'inference_images', 'img2.png') 
img = cv2.imread(impg_path)

# get some info on the image
height, width, channels = img.shape

line_thickness = round(0.002 * (height + width) / 2) + 1
# Load the best trained model
model = YOLO(os.path.join('.', 'runs', 'detect', 'yolo8s', 'weights', 'best.pt'))

# Inference time
results = model.predict(impg_path)
result = results[0]

# Let's see what we got
for box in result.boxes:

    x1, y1, x2, y2 = [
        round(x) for x in box.xyxy[0].tolist()
    ]
    class_id = box.cls[0].item()
    class_name = class_dict[int(class_id)]
    prob = round(box.conf[0].item(), 2)
    print("Object type:", class_name)
    print("Probability:", prob)
    
    #define text to be shown
    output_text = '{}, prob: {}'.format(class_name, prob)
    
    # show the bounding box
    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), colors[int(box.cls[0])], thickness=line_thickness, lineType=cv2.LINE_AA)
    
    # text regarding the class it belongs
    t_size = cv2.getTextSize(output_text, 0, fontScale=line_thickness / 3, thickness=line_thickness)[0]
    # print(t_size)
    # place the text in an appropriate place
    x = int(x1) if int(x1)+t_size[0] <= width else int(x2)-t_size[0]
    y = int(y1)-2 if int(y1)-1 <= height else int(y2)+2
    
    cv2.putText(img, output_text, (x, y), 0, line_thickness / 3, 
                colors[int(class_id)], thickness=line_thickness, lineType=cv2.LINE_AA)
    
# show the annotated image
cv2.imshow('inference_result', img)
cv2.waitKey(0)
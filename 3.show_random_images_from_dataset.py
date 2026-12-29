import cv2, os, random, glob

# set up the image folder and locations
img_folder = os.path.join('.','yolo_dataset', 'test', 'images')
label_folder = os.path.join('.','yolo_dataset', 'test', 'labels')

# pick a random image
random_img = ''
while not random_img.endswith('.jpg'):
    random_img = random.choice(os.listdir(img_folder))
img = cv2.imread(os.path.join(img_folder,random_img))

# # show that random image
# cv2.imshow(random_img, img)
# cv2.waitKey(0)

# set up some variables 
classes = ['Longitudinal Crack', 'Transverse Crack', 'Alligator Crack', 'Potholes']
colors = [(255,0,0) , # blue for Longitudinal Crack
          (0,255,0) , # green for Transverse Crack
          (0,0,255) , # red for Alligator Crack
          (0,0,0) # black for Potholes
]
line_thickness = round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1

# get the correspnding label file and load its data
img_label_name = random_img[:-4] + '.txt'
img_label = os.path.join(label_folder, img_label_name)

# get some info on the image
height, width, channels = img.shape

with open(img_label) as f:
    lines = lines = f.read().splitlines()

for line in lines:
    line = line.split(' ') 

    x_center, y_center, w, h = float(line[1])*width, float(line[2])*height, float(line[3])*width, float(line[4])*height
    x1 = round(x_center-w/2)
    y1 = round(y_center-h/2)
    x2 = round(x_center+w/2)
    y2 = round(y_center+h/2)

    # show the bounding box
    cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), colors[int(line[0])], thickness=line_thickness, lineType=cv2.LINE_AA)
    
    # text regarding the class it belongs
    t_size = cv2.getTextSize(classes[int(line[0])], 0, fontScale=line_thickness / 3, thickness=line_thickness)[0]
    # print(t_size)
    # place the text in an appropriate place
    x = int(x1) if int(x1)+t_size[0] <= width else int(x2)-t_size[0]
    y = int(y1)-2 if int(y1)-1 <= height else int(y2)+2
    
    cv2.putText(img, classes[int(line[0])], (x, y), 0, line_thickness / 3, 
                colors[int(line[0])], thickness=line_thickness, lineType=cv2.LINE_AA)

# show the annotated image [change size if needed]
if width > 1000:
    r = 1000/width
    dim = (1000, int(height*r))
    img = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
elif height > 900:
    r = 900/height
    dim = (int(width*r), 900)
    img = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
    
# show the annotated resized image
cv2.imshow(random_img, img)
cv2.waitKey(0)
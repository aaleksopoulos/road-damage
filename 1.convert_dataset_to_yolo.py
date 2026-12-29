from xml.dom import minidom
import bs4 as bs
import os
from pathlib import Path
import glob
from tqdm import tqdm
import shutil

def convert_to_yolo(filePath):

    class_dict = {
        "D00": 0, # Longitudinal Crack
        "D10": 1, # Transverse Crack
        "D20": 2, # Alligator Crack
        "D40": 3  # Potholes
    }
    
    # reading content
    file = open(filePath, "r")
    contents = file.read()

    # parsing
    soup = bs.BeautifulSoup(contents, 'xml')
    image_size = soup.find_all("size")[0]
    image_width = int(image_size.find_all("width")[0].get_text())
    image_height = int(image_size.find_all("height")[0].get_text())
    # print("w,h :", image_width, image_height)

    # Process Bounding Box
    objects = soup.find_all("object")

    # Placeholder
    bounding_box_list = []
    class_list = []

    for object in objects:
        
        # Object Class
        _class = object.find_all("name")[0].get_text()
        
        # Map the class to int number, if not defined -1
        _class = class_dict.get(_class, -1)
        class_list.append(_class)
        
        # Object Bounding Box
        _xmin = float(object.find_all("xmin")[0].get_text())
        _ymin = float(object.find_all("ymin")[0].get_text())
        _xmax = float(object.find_all("xmax")[0].get_text())
        _ymax = float(object.find_all("ymax")[0].get_text())

        # Convert to YOLOv8 Annotation
        # class x_center y_center width height
        w = (_xmax - _xmin)
        h = (_ymax - _ymin)
        cx = _xmin + (w/2)
        cy = _ymin + (h/2)

        # Normalize
        w = round((w / image_width), 4)
        h = round((h / image_height), 4)
        cx = round((cx / image_width), 4)
        cy = round((cy / image_height), 4)

        _bbox = [cx, cy, w, h]

        # print(_class, cx, cy, w, h)

        bounding_box_list.append(_bbox)

    # Get the current filename
    cfname = os.path.split(filePath)[1]
    out_fname = cfname.replace(".xml", ".txt")

    # Save the annotation txt in the same folder as the images
    cdir = Path(filePath).parents[2]
    out_dir = cdir / "images"

    # Check if the directory exists
    if not os.path.exists(out_dir):
        print('could not find images folder, path = {}'.format(cdir))
    
    # The file in the images folder
    fname = out_dir / out_fname

    # Write to the file
    with open(fname, 'w') as f:
        annotations = []
        for i in range(len(class_list)):
            if class_list[i] != -1:
                annotations.append("{} {} {} {} {}".format(str(class_list[i]), str(bounding_box_list[i][0]), str(bounding_box_list[i][1]), str(bounding_box_list[i][2]), str(bounding_box_list[i][3])))
        f.write('\n'.join(annotations))
             
countries = ['Japan', 'India', 'China_Drone', 'China_MotorBike', 'Czech', 'Norway', 'United_States']
# countries = ['Japan']
for country in countries:
    
    fileList = sorted(glob.glob(os.path.join('dataset', 'RDD2022', 'RDD2022_all_countries', country, 'train', 'annotations', 'xmls') + "/*.xml"))
    # Processing all the annotation
    for file in tqdm(fileList):
        convert_to_yolo(file)
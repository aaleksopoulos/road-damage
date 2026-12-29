#setting up the imports
import cv2, time, os
from PIL import Image
from ultralytics import YOLO
from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("-f", default='inference_images/img2.png', help="specify file -image or video -to be processed; default is inference_images/img2.png")
parser.add_argument("-d", default='inference_output', help="specify the folder to save the output, it will be created if it does not exist; default is inference_output")
parser.add_argument("-o", action="store_false", help="use in case of a headless device; the output will be saved in disk in any case")
args = parser.parse_args()

BASE_DIR = Path(__file__).resolve().parent
pwd = str(BASE_DIR)

#the video formats to be processed
video_formats = ('.mp4', '.avi', '.mov', '.mkv', '.m4v', '.wmv', '.webm', '.mpg', '.mpeg', '.ts')

#set the input source
if os.path.isfile(args.f):
    data_source = args.f
else:
    print(f"File {args.f} does not exist.")
    exit(1)

def is_valid_image(file_name):
    try:
        with Image.open(file_name) as img:
            img.verify()
            return True
    except (IOError, SyntaxError):
        return False

isValidVideo = data_source.lower().endswith(video_formats)

if not isValidVideo and not is_valid_image(data_source):
    print(f"File {data_source} is not a valid image or video file.")
    exit(1)

#if the filename ends with a video format, check if it is a valid video file
if isValidVideo:
    isVid, _ = cv2.VideoCapture(data_source).read()
    if not isVid:
        print(f"File {data_source} is not a valid video file.")
        exit(1)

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


def process_frame(frame_orig, model, frame_count=None, start_time=None, isVideo=False):
    # get some info on the image
    height, width, channels = frame_orig.shape

    line_thickness = round(0.002 * (height + width) / 2) + 1

    # Inference time
    results = model.predict(frame_orig, verbose=not isVideo)
    result = results[0]

    # Let's see what we got
    for box in result.boxes:

        x1, y1, x2, y2 = [
            round(x) for x in box.xyxy[0].tolist()
        ]
        class_id = box.cls[0].item()
        class_name = class_dict[int(class_id)]
        prob = round(box.conf[0].item(), 2)

        # a video has too many of them to print
        if not isVideo:
            print("Object type:", class_name)
            print("Probability:", prob)

        #define text to be shown
        output_text = '{}, prob: {}'.format(class_name, prob)

        # show the bounding box
        cv2.rectangle(frame_orig, (int(x1), int(y1)), (int(x2), int(y2)), colors[int(box.cls[0])], thickness=line_thickness, lineType=cv2.LINE_AA)

        # text regarding the class it belongs
        t_size = cv2.getTextSize(output_text, 0, fontScale=line_thickness / 3, thickness=line_thickness)[0]
        # print(t_size)
        # place the text in an appropriate place
        x = int(x1) if int(x1)+t_size[0] <= width else int(x2)-t_size[0]
        y = int(y1)-2 if int(y1)-1 <= height else int(y2)+2

        cv2.putText(frame_orig, output_text, (x, y), 0, line_thickness / 3,
                    colors[int(class_id)], thickness=line_thickness, lineType=cv2.LINE_AA)

    if isVideo:
        #counting the fps
        elapsed_time = time.time() - start_time
        fps = frame_count / elapsed_time

        #update the output image
        cv2.putText(frame_orig, f'FPS: {fps:.2f}', (width - 125, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (38, 0, 255), 1, cv2.LINE_AA)

    return frame_orig


# Load the best trained model
model = YOLO(os.path.join(pwd, 'runs', 'detect', 'yolo8s', 'weights', 'best.pt'))

#set the output folder, the name of the input file is kept
os.makedirs(args.d, exist_ok=True)
output_name = os.path.join(args.d, Path(data_source).stem + '_output')

if isValidVideo:
    output_path = output_name + '.mp4'

    #get the input video
    cap = cv2.VideoCapture(data_source)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_fps = round(cap.get(cv2.CAP_PROP_FPS), 2)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Use 'mp4v' codec for MP4 format
    out = cv2.VideoWriter(output_path, fourcc, frame_fps, (frame_width, frame_height))  # Output file will be in MP4 format

    if not out.isOpened():
        print(f"Could not create the file {output_path}.")
        exit(1)

    #to count the fps
    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame_orig = cap.read()
        if ret:
            frame_count += 1
            output_frame = process_frame(frame_orig, model, frame_count, start_time, True)
            out.write(output_frame)
            if args.o:
                cv2.imshow('inference_result', output_frame)
                #press q to stop
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        else:
            break

    #clean up the mess
    cap.release()
    out.release()
    print(f"{frame_count} frames processed, the output is saved in {output_path}")
    if args.o:
        cv2.destroyAllWindows()
else:
    output_path = output_name + '.jpg'

    #get the input image
    frame_orig = cv2.imread(data_source)
    if frame_orig is None:
        print(f"File {data_source} is not a valid image file.")
        exit(1)

    output_frame = process_frame(frame_orig, model)
    if not cv2.imwrite(output_path, output_frame):
        print(f"Could not create the file {output_path}.")
        exit(1)
    print(f"The output is saved in {output_path}")

    # show the annotated image
    if args.o:
        cv2.imshow('inference_result', output_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

from yolosplitter import YoloSplitter
import os,shutil
import pandas as pd

# set up the yolosplitter
ys = YoloSplitter(imgFormat=['.jpg'], labelFormat=['.txt'] )

# delete the output folder, it will cause errors if it exists
if os.path.exists('yolo_dataset'):
    shutil.rmtree('yolo_dataset')

countries = ['Japan', 'India', 'China_Drone', 'China_MotorBike', 'Czech', 'Norway', 'United_States']
# countries = ['Japan']

# temporary folder to merge all the datasets in one place
# not the best approach, but it will do the trick
if os.path.exists('temp'):
    shutil.rmtree('temp')
os.mkdir('temp')

for country in countries:  
    current_dataset_dir = os.path.join('dataset', 'RDD2022', 'RDD2022_all_countries', country, 'train', 'images')
    files = os.listdir(current_dataset_dir)
    for file in files:
        shutil.copy2(os.path.join(current_dataset_dir, file), 'temp')
print('copying of files complete, setting up the YOLO dataset')

df = ys.from_mixed_dir(input_dir=str('temp'), ratio=(0.7,0.2,0.1), return_df=True)

# save some info from the dataset
df.to_csv('yolo_dataset.csv', index=False)
# print(ys.show_errors())
print(ys.get_dataframe())

# save the splitted dataset in YOLO format
ys.save_split(output_dir="yolo_dataset")

# delete the temp folder, no more needed
if os.path.exists('temp'):
    shutil.rmtree('temp')
    
# move yaml file up one folder [caused some issues when training - not tested yet]
shutil.move(os.path.join('.', 'yolo_dataset', 'data.yaml'), os.path.join('.', 'data.yaml'))
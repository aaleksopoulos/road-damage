# Road damage detection

A YOLOv8 model that finds cracks and potholes in photos taken from a car. I trained it in April 2024, on a laptop CPU, to show what could be done for road maintenance. In December 2026 I found it on an old hard drive, tested it properly and published it.

![Cracks found on a road the model had not seen](images/new_road.jpg)

*Four frames from a video that was not part of the training data.*

## Results

| | Validation | Test |
|---|---|---|
| Images | 4,753 | 2,377 |
| Precision | 0.548 | 0.549 |
| Recall | 0.428 | 0.423 |
| **mAP50** | **0.443** | **0.441** |
| mAP50-95 | 0.210 | 0.210 |

The test images were set aside in 2024 and used once, in December 2026, with nothing changed afterwards. The two columns agree, so choosing the best epoch on the validation images did not flatter the result.

By type of damage:

| Class | Damage | Validation mAP50 | Test mAP50 | Test precision | Test recall |
|---|---|---|---|---|---|
| 0 | Longitudinal crack | 0.417 | 0.423 | 0.567 | 0.412 |
| 1 | Transverse crack | 0.444 | 0.465 | 0.543 | 0.440 |
| 2 | Alligator crack | 0.562 | 0.549 | 0.567 | 0.542 |
| 3 | Pothole | 0.349 | 0.327 | 0.518 | 0.298 |

**It rarely confuses one type with another. Its problem is what it misses**, above all potholes: it finds 3 in 10. That is a poor result for maintenance, where a missed pothole costs more than a false alarm.

For comparison, [a 2025 paper](https://arxiv.org/abs/2505.08882) reports an mAP50 of 0.597 for YOLOv8s on the same four classes, with 640 px images and 187 epochs. I used 320 px and 20 epochs. The split is different, so the two numbers are only roughly comparable.

### On a new road

I ran it on 60 frames of a foggy avenue in California. It drew 11 boxes, and 10 of them were on a real dark line in the asphalt, a crack or a joint. On 6 seconds of a motorway in good condition it drew 2 boxes, both wrong. I did not count what it missed.

## How it was trained

| | |
|---|---|
| Data | [RDD2022](https://github.com/sekilab/RoadDamageDetector), 23,767 images with 55,007 damages, from Japan, India, China, Czechia, Norway and the United States |
| Split | 70% training, 20% validation, 10% test, at random |
| Model | YOLOv8s, starting from the standard COCO weights |
| Settings | 320 px, 20 epochs, batch 32, no mosaic |
| Time | 41 hours on a 5th generation Intel i5, without a GPU |

The curves and all the settings are in `runs/detect/yolo8s/`.

## Known problems

- **It never saw an undamaged road.** About 14,600 images without any of the four damages were dropped when the data was split. On good roads it may give more false alarms than the numbers suggest.
- **The split may be too easy.** For 67% of the validation images, the image with the previous or next number is in the training set. If those show the same spot, both columns above are too high. I have not checked how often that happens.
- **Small damage is hard at 320 px.** One box in ten has a side shorter than 8 pixels at that size.
- **One training run.** Nothing was tuned or compared.

## Try it

```
pip install -r requirements.txt
python 5.inference.py
python 5.inference.py -f road.mp4
python 5.inference.py -f road.mp4 -d results -o
```

-f is the photo or video. Without it, the script runs on img2.png and marks it.
-d is the output folder, inference_output by default. road.mp4 is saved there as road_output.mp4, and photos are saved there too.
-o runs without a window, as in your main.py.
To stop early, press q, or Ctrl+C when there is no window. The part already processed is saved.

To repeat the whole work, download RDD2022 into `dataset/RDD2022/RDD2022_all_countries/` and run the scripts in order:

| Script | What it does |
|---|---|
| `1.convert_dataset_to_yolo.py` | converts the annotations from XML to the YOLO format |
| `2.split_dataset.py` | makes the three sets. **It deletes `yolo_dataset` and splits again at random** |
| `3.show_random_images_from_dataset.py` | shows a random test image with its labels |
| `4.train_yolo_model.py` | trains the model |
| `5.inference.py` | runs it on one photo |

A new split will differ from mine. `yolo_dataset.csv` lists which image went to which set. With those sets in place, this gives the test column:

```
yolo detect val model=runs/detect/yolo8s/weights/best.pt data=data.yaml split=test imgsz=320
```

`constraints.txt` has the exact package versions of 2024. To use them: `pip install -r requirements.txt -c constraints.txt`, with Python 3.10 to 3.12.

## Next

1. Turn detections into something a maintenance team can use: a list of damage per 500 m, on a map. My [lane marking project](https://github.com/aaleksopoulos/road-marking-condition) already does this for road markings.
2. Train again at 640 px, with the undamaged images included and neighbouring images kept in the same set.
3. Follow the same damage over time. In maintenance, a small crack that grows fast can be more urgent than a large one that does not.

## How it was made

I wrote the scripts and trained the model myself in 2024. The 2026 review, the check on new video and this page were done with Claude, an AI assistant.

## Credits

- Data: Arya et al., *RDD2022: A multi-national image dataset for automatic road damage detection*, Geoscience Data Journal, 2024. The images are under CC BY-SA 4.0 and are not included here.
- Model: [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), AGPL-3.0.
- The road photos on this page and in `inference_images/` are from [comma2k19](https://github.com/commaai/comma2k19), MIT licence (`images/LICENSE-comma2k19.txt`).

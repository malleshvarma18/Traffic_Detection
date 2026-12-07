# Traffic density estimation for traffic monitoring cameras
## Usage
### Camera calibration

#### Step 1: Pick up vehicle images
+ Collect vehicle image data from traffic surveillance cameras.
+ Examples are shown below.
+ Recommended for more than 5 vehicles.

![vehicle_images](assets/vehicle_images.png)

#### Step 2: Label vehicles
+ Label the key points of each vehicle through [labelme](https://github.com/wkentaro/labelme).
+ Examples are shown below.
+ Recommended for more than 6 key points
![vehicle_labels](assets/vehicle_label.png)

#### Step 3: Prepare your vehicle model data
+ You can make your own vehicle model data.
+ The key points can be the location of the *headlight, taillight, license plate, wiper, etc*.
+ An example of the data structure of the vehicle model data is listed below

```json
{
  "Toyota_Corolla": [
    [0.27, -4.28, 0.74],
    [1.51, -4.28, 0.74],
    [0.89, -4.65, 0.45],
    [0.89, -3.53, 1.02],
    [-0.05, -3.06, 1.04],
    [1.83, -3.06, 1.04],
    [1.78, -0.2, 0.87],
    [0, 0.2, 0.87]
  ]
}, 
  "Toyota_Prius": ...
```

#### Step 4: Manage your data
+ You can store your data into the below fashion

```
Camera Calibration  
└───Camera Code
    └───images
    │   │   vehicle_01.jpg
    │   │   vehicle_02.jpg
    │   │   ...
    │ 
    └───labels
    │   │   vehicle_01.json
    │   │   vehicle_02.json
    │   │   ...
    │ 
    └───objects
        │   vehicle_3dkeypoints.json
```

#### Step 5: Run the calibration
Please run the script camera_calibration/main.py. 

There are also some hyperparameters to set. You can look into the camera_calibration/main.py for detailed information.


### Vehicle detection
#### Step 1: Clone the YOLO-v5 repo
You can clone the YOLO-v5 repo [here](https://github.com/ultralytics/yolov5.git).

#### Step 2: Download the weight files
The pretrained weight files for the vehicle detection model can be downloaded from Google Drive, links are shown [here](vehicle_detection/download_weights.txt).

#### Step 3: Detect vehicles
Once cloned the repo and downloaded the weight files, you can use yolo-v5 to detect vehicles from your own dataset.

### Traffic density estimation
The `traffic_density` module connects the calibrated camera (`pf_results.json`), a `labelme` road/lane ROI (`road_area`, `lane_1..lane_N`, and optional `real_length`), and YOLO vehicle detection/tracking to estimate per-lane and road-wide traffic density.

It also addresses two documented limitations of the base paper:
1. **Per-lane ground-contact assignment (`--anchor ground` vs `--anchor center` / `--anchor compare`)**: assigns vehicles by bottom-center road contact rather than bounding-box center, eliminating lane-shift errors for tall buses/trucks on curved roads, with per-lane calibrated lengths.
2. **Multi-class PCE-weighted density**: tracks per-class vehicle counts (`car`, `motorcycle`, `bus`, `truck`) and computes Passenger Car Equivalent density (`PCE/km` and `PCE/km/lane`).

#### Quick test on the sample `K109F` dataset with base-paper vs. proposed comparison
```bash
python traffic_density/estimate_density.py --backend labels --anchor compare
```

#### Run with local YOLOv5 (`../yolov5`) for multi-class PCE density
```bash
python traffic_density/estimate_density.py --backend yolov5 --imgsz 1280 --anchor compare
```

#### Run on video or RTSP stream with Ultralytics + ByteTrack tracking
```bash
python traffic_density/estimate_density.py --backend ultralytics --track --source path/to/video.mp4 --smooth_window 15
```

Outputs (annotated images or `density_output.mp4`, `density_summary.csv`, `lane_summary.csv`, `anchor_comparison.csv`, and `density_summary.json`) are saved to `examples/traffic_density/outputs` by default (override with `--save_dir`).

##
Please contact Zijian Hu (zijian.hu@connect.polyu.hk) if you got any questions.

###
Tracking github address: https://github.com/mikel-brostrom/yolov8_tracking
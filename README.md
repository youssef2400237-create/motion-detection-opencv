# Motion Detection with OpenCV

Finds moving objects in fixed-camera video, draws boxes around them, and decides whether a clip is moving or still. It uses classical image processing and machine learning, with no deep learning. University team project.

## How it works

1. Blur each frame to remove noise
2. Find changes with frame differencing or MOG2 background subtraction
3. Clean the mask and turn it into bounding boxes
4. Describe each clip with 7 motion features
5. Classify it with KNN, Random Forest or SVM

## Results on 68 test clips

| Method | Accuracy |
| --- | --- |
| MOG2 with a threshold | 82.4% |
| Frame differencing with a threshold | 91.2% |
| KNN | 95.6% |
| Random Forest | 97.1% |
| SVM | 98.5% |

The three classifiers are only one or two clips apart, so this test set is too small to call one of them the best.

## Run

```bash
pip install -r requirements.txt
python src/detect.py my_video.mp4 mog2
```

`detect.py` works on any video. The training scripts need the activity clips in `data/raw`, which are not included.

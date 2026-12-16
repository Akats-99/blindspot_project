"""Service 2: nhận diện đối tượng bằng ảnh (YOLO + ByteTrack)."""
from dataclasses import dataclass

from . import config


@dataclass
class Detection:
    track_id: int
    cls_name: str
    conf: float
    bbox: tuple  # x1, y1, x2, y2 (pixel)


class YoloDetector:
    def __init__(self, model_path=config.MODEL_PATH, conf=config.CONF,
                 imgsz=config.IMGSZ, device=None):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.conf, self.imgsz, self.device = conf, imgsz, device
        names = self.model.names
        self.names = names
        # Model COCO gốc: lọc lớp phương tiện; model tự train: lấy hết các lớp
        if len(names) == 80:
            self.class_filter = list(config.COCO_VEHICLES)
            self.rename = config.COCO_VEHICLES
        else:
            self.class_filter = None
            self.rename = {int(k): str(v).replace("_", " ") for k, v in names.items()}

    def detect(self, frame):
        r = self.model.track(
            frame, persist=True, tracker="bytetrack.yaml", conf=self.conf,
            imgsz=self.imgsz, classes=self.class_filter, verbose=False,
            device=self.device,
        )[0]
        out = []
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            return out
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        conf = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1] * len(cls)
        for b, c, p, i in zip(xyxy, cls, conf, ids):
            out.append(Detection(int(i), self.rename.get(int(c), str(c)), float(p),
                                 tuple(float(v) for v in b)))
        return out

    def reset(self):
        """Gọi khi đổi video để xoá trạng thái tracker."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None:
            predictor.trackers = []
            predictor.vid_path = [None] * len(getattr(predictor, "vid_path", [1]))

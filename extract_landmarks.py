# Group: C06 | Members: 100564529, 100564772, 100564578
"""Image preparation (256x256 crop/resize) and MediaPipe landmark extraction (Tasks 4 & 5)."""

import csv
from pathlib import Path

FEATURE_COLUMNS = [f"{axis}_{i}" for i in range(21) for axis in ("x", "y", "z")]
CSV_COLUMNS = ["sample_id", *FEATURE_COLUMNS, "target"]
DEFAULT_TASK_MODEL = "models/hand_landmarker.task"


def centre_crop_and_resize(image_bgr, size: int = 256, y_offset_ratio: float = 0.0):
    """Crop a square region from image_bgr and resize to size x size.

    Args:
        image_bgr: Input BGR image array.
        size: Output square dimension (default 256).
        y_offset_ratio: Optional vertical shift (-0.5 top-aligned .. +0.5 bottom-aligned).
    """
    import cv2

    h, w = image_bgr.shape[:2]
    side = min(h, w)
    max_top = h - side
    top = int(round((max_top / 2.0) * (1.0 + 2.0 * y_offset_ratio)))
    top = max(0, min(max_top, top))
    left = (w - side) // 2
    cropped = image_bgr[top : top + side, left : left + side]
    return cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)


def smart_hand_square_crop(image_bgr, size: int = 256):
    """Crop a square centered around the hand/skin region and resize to size x size."""
    import cv2
    import numpy as np

    h, w = image_bgr.shape[:2]
    side = min(h, w)

    # Use YCrCb skin mask to locate the topmost fingertip so fingers are never clipped
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    ys, xs = np.where(mask > 0)

    if len(ys) > 200:
        hand_top = int(np.percentile(ys, 1))
        margin = max(24, int(0.06 * h))
        top = max(0, min(h - side, hand_top - margin))
        left = (w - side) // 2
        if w > h:
            hand_cx = int(np.mean(xs))
            left = max(0, min(w - side, hand_cx - side // 2))
        cropped = image_bgr[top : top + side, left : left + side]
        return cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)

    return centre_crop_and_resize(image_bgr, size=size)


def prepare_student_dataset(
    student_raw_dir: str,
    student_id: str,
    out_dir: str = "dataset",
    size: int = 256,
    clean_existing_for_student: bool = True,
):
    """Prepare one student's raw A-Z folders into dataset/<LETTER>/<studentID>_<LETTER>_<N>.jpg."""
    import cv2

    raw_path = Path(student_raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    total_saved = 0

    for letter_dir in sorted(raw_path.iterdir()):
        if not letter_dir.is_dir():
            continue
        letter = letter_dir.name.strip().upper()
        if len(letter) != 1 or not ("A" <= letter <= "Z"):
            continue

        dest_dir = out_path / letter
        dest_dir.mkdir(parents=True, exist_ok=True)

        if clean_existing_for_student:
            for old_file in dest_dir.glob(f"{student_id}_{letter}_*.jpg"):
                old_file.unlink()

        img_files = sorted(
            f for f in letter_dir.iterdir()
            if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        )
        for idx, img_file in enumerate(img_files, start=1):
            img = cv2.imread(str(img_file))
            if img is None:
                print(f"Warning: failed to read {img_file}")
                continue
            processed = smart_hand_square_crop(img, size=size)
            dest_file = dest_dir / f"{student_id}_{letter}_{idx}.jpg"
            cv2.imwrite(str(dest_file), processed, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            total_saved += 1

    print(f"Prepared {total_saved} images ({size}x{size}) for student {student_id} in {out_path}")
    return total_saved


def batch_prepare_images(raw_dir: str, out_dir: str, size: int = 256):
    """Batch-crop and resize images preserving relative folder structure."""
    import cv2

    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    count = 0

    for img_path in sorted(raw_path.rglob("*")):
        if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        processed = smart_hand_square_crop(img, size=size)
        rel = img_path.relative_to(raw_path)
        dest = (out_path / rel).with_suffix(".jpg")
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), processed, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        count += 1

    print(f"Prepared {count} images ({size}x{size}) in {out_path}")


class HandLandmarkExtractor:
    """Wrapper supporting both MediaPipe solutions.hands and tasks.vision.HandLandmarker."""

    def __init__(
        self,
        static_image_mode: bool = True,
        min_detection_confidence: float = 0.5,
        task_model_path: str = DEFAULT_TASK_MODEL,
    ):
        import mediapipe as mp

        self._backend = None
        self._mp = mp

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._backend = "solutions"
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=1,
                min_detection_confidence=min_detection_confidence,
            )
            return

        # MediaPipe >= 0.10.30 / 1.x Tasks API
        model_file = Path(task_model_path)
        if not model_file.exists():
            raise FileNotFoundError(
                f"MediaPipe {getattr(mp, '__version__', '')} uses HandLandmarker and needs "
                f"{model_file}. Download hand_landmarker.task to {model_file} or install mediapipe==0.10.21."
            )

        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        base_options = mp_python.BaseOptions(model_asset_path=str(model_file))
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=min_detection_confidence,
        )
        self._backend = "tasks"
        self._detector = mp_vision.HandLandmarker.create_from_options(options)

    def extract_from_bgr(self, image_bgr) -> list[float]:
        """Return 63 floats [x_0, y_0, z_0, ..., z_20], or 63 zeros if no hand detected."""
        coords, _ = self.extract_with_points_from_bgr(image_bgr)
        return coords

    def extract_with_points_from_bgr(self, image_bgr) -> tuple[list[float], list[tuple[float, float]]]:
        """Return (63_coords, [(x, y), ...]) or (63 zeros, []) if no hand detected."""
        import cv2

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if self._backend == "solutions":
            results = self._hands.process(rgb)
            if not results.multi_hand_landmarks:
                return [0.0] * 63, []
            landmarks = results.multi_hand_landmarks[0].landmark
        else:
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            results = self._detector.detect(mp_image)
            if not results.hand_landmarks:
                return [0.0] * 63, []
            landmarks = results.hand_landmarks[0]

        coords = []
        points_2d = []
        for lm in landmarks:
            coords.extend([float(lm.x), float(lm.y), float(lm.z)])
            points_2d.append((float(lm.x), float(lm.y)))
        return coords, points_2d

    def close(self):
        """Release MediaPipe resources."""
        if self._backend == "solutions":
            self._hands.close()
        elif self._backend == "tasks":
            self._detector.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def extract_dataset_landmarks(
    dataset_dir: str = "dataset",
    output_csv: str = "data/cw_data.csv",
    task_model_path: str = DEFAULT_TASK_MODEL,
):
    """Extract 63 landmark features for every image in dataset_dir/<LETTER>/*.jpg."""
    import cv2

    root = Path(dataset_dir)
    out_file = Path(output_csv)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    zero_files = []
    sample_idx = 0

    with HandLandmarkExtractor(
        static_image_mode=True,
        min_detection_confidence=0.5,
        task_model_path=task_model_path,
    ) as extractor:
        for letter_dir in sorted(root.iterdir()):
            if not letter_dir.is_dir():
                continue
            label = letter_dir.name.strip().upper()
            if len(label) != 1 or not ("A" <= label <= "Z"):
                continue

            for img_file in sorted(letter_dir.iterdir()):
                if img_file.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                img = cv2.imread(str(img_file))
                if img is None:
                    continue
                sample_idx += 1
                feats = extractor.extract_from_bgr(img)
                if all(v == 0.0 for v in feats):
                    zero_files.append(str(img_file))
                rows.append([sample_idx, *feats, label])

    with open(out_file, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)

    print(
        f"Saved {len(rows)} samples to {out_file} "
        f"({len(zero_files)} undetected/zero-vector noise rows)."
    )
    if zero_files:
        print("Undetected images:", zero_files[:10])


if __name__ == "__main__":
    extract_dataset_landmarks()

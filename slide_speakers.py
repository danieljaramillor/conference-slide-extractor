"""Use a local face detector and slide evidence to distinguish camera footage."""
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

from slide_regions import extract
from slide_transitions import capture_runs


MODEL = Path(__file__).with_name('assets') / 'yunet' / 'face_detection_yunet_2023mar.onnx'
ENGINE = 'opencv-yunet-2023mar'
SPEAKER_ONLY = 'probable speaker-only frame (auto-excluded)'
CHECK_SPEAKER = 'check whether slide content is visible'


def create_detector():
    # Passing bytes also works when a Windows username or workspace path contains non-ASCII text.
    return cv2.FaceDetectorYN.create('onnx', MODEL.read_bytes(), b'', (640, 640), .72, .3, 200)


def has_slide_text(item):
    """Keep useful text inside the frame while treating lower thirds as ambiguous."""
    ocr = item.get('ocr', {})
    if ocr.get('status') != 'ok':
        return False
    lines = ocr.get('lines', [])
    if not lines:
        return ocr.get('characters', 0) >= 15
    height = item['slide_height']
    body = []
    for line in lines:
        count = sum(char.isalnum() for char in line['text'])
        if line['score'] < .78 or count < 3:
            continue
        center = sum(point[1] for point in line['box']) / len(line['box']) / height
        if .04 <= center < .78:
            if count >= 10 or (line['score'] >= .9 and line.get('height', 0) / height >= .033):
                return True
            body.append(count)
    return sum(body) >= 15


def is_protected_slide(item):
    return item['crop_mode'] in {'manual', 'projected-screen', 'presenter-slide'} or has_slide_text(item)


def _detect_people(detector, slide):
    height, width = slide.shape[:2]
    scale = min(4., 640 / max(height, width))
    width, height = max(2, round(width * scale)), max(2, round(height * scale))
    interpolation = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
    image = cv2.resize(slide, (width, height), interpolation=interpolation)
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    people = []
    if faces is not None:
        for face in faces:
            x, y, w, h = face[:4] / [width, height, width, height]
            area = w * h
            center = (x + w / 2, y + h / 2)
            if area >= .012 and h >= .13 and .08 < center[0] < .92 and y < .67:
                people.append((area, float(face[-1]), center))
    return people, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _camera_observation(detector, pane):
    people, gray = _detect_people(detector, pane)
    if np.mean(gray < 70) < .86:
        return None
    if len(people) == 1:
        area, score, center = people[0]
        if area >= .017 and score >= .85:
            return center
    if not people and np.mean(gray < 27) >= .985:
        return ()  # Empty stage at the edge of a camera shot.
    return None


def confirmed_broadcast_cameras(items, detector, read_original, read_pane_text):
    """Verify moving camera footage in a pane established by adjacent real slides."""
    confirmed = set()

    def pane(item):
        return extract(read_original(item), {'crop': item['_broadcast_camera_crop'], 'quad': None})

    def observe(item):
        if '_broadcast_camera_crop' not in item or item.get('transition_review') or item.get('crossfade'):
            return None
        try:
            return _camera_observation(detector, pane(item))
        except (OSError, ValueError, cv2.error):
            return None

    candidates = [item for item in items if '_broadcast_camera_crop' in item]
    for run in capture_runs(candidates):
        observations = ((item, observe(item)) for item in run)
        key = lambda entry: entry[0]['_broadcast_camera_crop'] if entry[1] is not None else None
        for crop, segment in groupby(observations, key):
            if crop is None:
                continue
            entries = list(segment)
            centers = [location for _, location in entries if location]
            if len(centers) < 3 or np.ptp(centers, axis=0).max() < .04:
                continue
            for item, _ in entries:
                try:
                    ocr = read_pane_text(pane(item))
                except (OSError, ValueError, RuntimeError, cv2.error):
                    continue
                if ocr.get('status') == 'ok' and ocr.get('characters', 0) < 12:
                    confirmed.add(item['id'])
    return confirmed


def speaker_status(detector, slide, item):
    """Exclude only clear dark camera shots; flag ambiguous images for review."""
    if is_protected_slide(item):
        return None
    people, gray = _detect_people(detector, slide)
    if not people:
        return None
    dark_stage = float(np.mean(gray < 70)) >= .76
    confident_face = any(area >= .017 and score >= .80 for area, score, _ in people)
    verified_text = item.get('ocr', {}).get('status') == 'ok'
    camera_inset = item['crop_mode'] in {'auto-inset', 'auto-perspective'}
    if dark_stage and confident_face and verified_text and camera_inset and not item.get('crossfade'):
        return 'speaker-only'
    return 'review'

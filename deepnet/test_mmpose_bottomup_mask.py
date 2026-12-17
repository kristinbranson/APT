"""Tests that the bottom-up mmpose training augmentation (DEKR) keeps the heatmap loss mask aligned with the image
content and the keypoints when a sample is flipped.

With multi_loss_mask on, the regions where the loss is computed are passed to mmpose as segmentation polygons,
and BottomupGetHeatmapMask rasterises them, warps them with the affine of BottomupRandomAffine and then flips the
result. That is only correct if the image itself was flipped after the affine. If RandomFlip runs before the affine,
the image is flipped and then warped, but the mask is warped and then flipped, so it lands in the wrong place
whenever the affine has any rotation, shift or scale.

  python test_mmpose_bottomup_mask.py      (or: pytest test_mmpose_bottomup_mask.py)
"""
import numpy as np
from mmengine.dataset import Compose
from mmengine.registry import init_default_scope

from Pose_mmpose_new import create_mmpose_cfg
from test_mmpose_bottomup_flip import DEKR_CONFIG_FILE, make_conf

SEED_COUNT = 40


def augment_with_flip(imsz, image_wh, seed):
  """Runs APT's train-time augmentation, with flipping forced on and a strong random affine, on a black image_wh image
  holding two white squares. Each square holds one keypoint at its centre and is also given to the pipeline as a
  region of the loss mask. Returns (augmented image, augmented keypoints, mask), where the mask is the one that
  BottomupGetHeatmapMask produces, at the size of the network input."""
  init_default_scope('mmpose')
  conf = make_conf('dekr', imsz)
  conf.multi_loss_mask = True
  conf.rrange = 60
  conf.trange = 100
  conf.scale_factor_range = 1.5
  cfg = create_mmpose_cfg(conf, DEKR_CONFIG_FILE, 'test')
  stages = []
  for stage in cfg.train_dataloader.dataset.pipeline:
    if stage['type'] in ['LoadImage', 'GenerateTarget', 'PackPoseInputs']:
      continue
    stage = dict(stage)
    if stage['type'] in ['RandomFlip', 'APTBottomupRandomFlip']:
      stage['prob'] = 1.
    stages.append(stage)
  assert 'BottomupGetHeatmapMask' in [stage['type'] for stage in stages]
  image_width, image_height = image_wh
  img = np.zeros((image_height, image_width, 3), np.uint8)
  keypoints = np.array([[[100., 150.], [image_width - 120., image_height - 90.]]], np.float32)
  invalid_segs = []
  for x, y in keypoints[0]:
    x0, x1, y0, y1 = int(x) - 20, int(x) + 20, int(y) - 20, int(y) + 20
    img[y0:y1, x0:x1] = 255
    invalid_segs.append([[float(x0), float(y0), float(x1), float(y0), float(x1), float(y1), float(x0), float(y1)]])
  results = dict(img=img, img_shape=img.shape[:2], ori_shape=img.shape[:2],
                 keypoints=keypoints, keypoints_visible=np.ones((1, 2), np.float32),
                 bbox=np.array([[50., 50., image_width - 50., image_height - 50.]], np.float32),
                 area=np.array([1.], np.float32), flip_indices=[0, 1], id=0, img_id=0, invalid_segs=invalid_segs)
  np.random.seed(seed)
  out = Compose(stages)(results)
  assert out['flip'], 'flip was forced on'
  return out['img'], out['keypoints'][0], out['heatmap_mask']


def mask_iou_with_content(img, mask):
  """IoU between the loss mask and the white squares of the augmented image."""
  content = img[..., 0] > 127
  assert content.shape == mask.shape, f'{content.shape} != {mask.shape}'
  return (content & mask).sum() / max((content | mask).sum(), 1)


def check_mask_alignment(imsz, image_wh):
  """The strong random affine sometimes moves a square out of the frame, so only samples whose keypoints are both
  well inside the frame are checked."""
  checked_count = 0
  for seed in range(SEED_COUNT):
    img, keypoints, mask = augment_with_flip(imsz, image_wh, seed)
    margin = 30
    is_inside = all(margin <= x < img.shape[1] - margin and margin <= y < img.shape[0] - margin for x, y in keypoints)
    if not is_inside:
      continue
    checked_count += 1
    iou = mask_iou_with_content(img, mask.astype(bool))
    assert iou > 0.95, \
      f'loss mask does not cover the image content after flipping: IoU {iou:.2f} (seed {seed}, input {imsz}, frame {image_wh})'
    for x, y in keypoints:
      assert mask[int(round(y)), int(round(x))], f'keypoint ({x:.0f}, {y:.0f}) is outside the loss mask (seed {seed})'
  assert checked_count >= 5, f'only {checked_count} of {SEED_COUNT} augmentations kept the squares in the frame'


def test_dekr_flip_keeps_loss_mask_on_image_content_non_square_input():
  """DEKR, network input 1280x736 (non-square), 720x576 frames."""
  check_mask_alignment((736, 1280), (720, 576))


def test_dekr_flip_keeps_loss_mask_on_image_content_same_size_frames():
  """DEKR, frames the same size as the non-square network input."""
  check_mask_alignment((736, 1280), (1280, 736))


def test_dekr_flip_keeps_loss_mask_on_image_content_square_input():
  """DEKR, square network input and frames, as in the ratcity crop models."""
  check_mask_alignment((576, 576), (640, 640))


if __name__ == '__main__':
  for name, fn in list(globals().items()):
    if name.startswith('test_'):
      fn()
  print('all passed')

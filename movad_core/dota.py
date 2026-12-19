import os
import json
import ctypes
import numpy as np
import torch
import platform

from random import Random, randint
from copy import deepcopy
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from pytorchvideo import transforms as T

from torch.utils.data import DataLoader, default_collate
from movad_core.data_transform import pad_collate_videos, pad_frames, padding, RandomVerticalFlip, RandomHorizontalFlip


anomalies = [
    'start_stop_or_stationary',  # 1 ST
    'moving_ahead_or_waiting',  # 2 AH
    'lateral',  # 3 LA
    'oncoming',  # 4 OC
    'turning',  # 5 TC
    'pedestrian',  # 6 VP
    'obstacle',  # 7 VO
    'leave_to_right',  # 8 OO-r
    'leave_to_left',  # 9 OO-l
    'unknown',  # 10 UK
]


def read_file(path):
    return np.asarray(Image.open(path))


def _frames_to_tensor(frames):
    # Keep uint8 frames, pad_frames hold integers 0..255.
    return torch.from_numpy(np.asarray(frames, dtype=np.uint8))


def _thwc_to_tchw(x):
    return x.permute(0, 3, 1, 2)


def _div255(x):
    return x / 255.0


_worker_libc = None  # set in train-loader workers whose malloc keeps freed memory


def _train_worker_init(_worker_id):
    # Large freed buffers stay in the heap instead of a fresh mmap (page faults) per allocation.
    global _worker_libc
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt(-4, 0)  # M_MMAP_MAX
        libc.mallopt(-1, 2**31 - 1)  # M_TRIM_THRESHOLD
        _worker_libc = libc if hasattr(libc, "malloc_trim") else None
    except (OSError, AttributeError):
        pass


def _train_collate(batch):
    out = default_collate(batch)
    if _worker_libc is not None:
        # Free the samples and return the heap to the OS once per batch, so an idle worker holds no batch memory.
        batch.clear()
        _worker_libc.malloc_trim(0)
    return out


def has_objects(ann):
    return sum([len(labels['objects']) for labels in ann['labels']]) != 0


def gt_cls_target(curtime_batch, toa_batch, tea_batch):
    return (
        (toa_batch >= 0) &
        (curtime_batch >= toa_batch) & (
            (curtime_batch < tea_batch) |
            # case when sub batch end with a positive frame
            (toa_batch == tea_batch)
        )
    )


class AnomalySubBatch(object):
    def __init__(self, dota, index):
        key = dota.keys[index]
        num_frames = dota.metadata[key]['num_frames']
        self.begin, self.end = dota._get_random_subbatch(num_frames)
        # negative case
        if self.end >= dota.metadata[key]['anomaly_start'] and \
                self.begin <= dota.metadata[key]['anomaly_end']:
            self.label = 1
            self.a_start = max(
                0, dota.metadata[key]['anomaly_start'] - self.begin
            )
            self.a_end = min(
                dota.metadata[key]['anomaly_end'] - self.begin,
                self.end - self.begin
            )
        else:
            self.label = -1
            self.a_start = -1
            self.a_end = -1


class Dota(Dataset):
    letterbox = None  # (rows, cols): read_video returns pad_frames-letterboxed uint8 frames
    video_dtype = None  # dtype the final video sample is cast to
    zoom_min = 1.0  # < 1: each clip is a random crop of zoom_min..1 of the frame's width and height

    def __init__(
            self, root_path, phase,
            transforms={'image': None},
            VCL=None,
            vertical_flip_prob=0., horizontal_flip_prob=0.,
            letterbox=None, video_dtype=None, zoom_min=1.0):
        self.root_path = root_path
        self.phase = phase  # 'train', 'test', 'play'
        self.transforms = transforms
        self.fps = 10
        self.VCL = VCL
        self.letterbox = letterbox
        self.video_dtype = video_dtype
        self.zoom_min = float(zoom_min)

        if vertical_flip_prob > 0.:
            self.vflipper = RandomVerticalFlip(vertical_flip_prob)

        if horizontal_flip_prob > 0.:
            self.hflipper = RandomHorizontalFlip(horizontal_flip_prob)

        self.get_data_list()

    def get_data_list(self):
        list_file = os.path.join(
            self.root_path, 'metadata', 'metadata_{}.json'.format(self.phase))
        assert os.path.exists(list_file), \
            "File does not exist! %s" % (list_file)
        with open(list_file, 'r') as f:
            self.metadata = json.load(f)

        # load annotations
        self._load_anns()
        # clean wrong metadata and reload
        self._filter_wrong_metadata()
        self._load_anns()

        # Cache sorted frame file lists — avoid os.listdir on every __getitem__
        self._frame_files = {}
        for key in self.keys:
            frames_dir = os.path.join(self.root_path, 'frames', key, 'images')
            self._frame_files[key] = sorted(os.listdir(frames_dir))

        # video_name → metadata index
        self._key_index = {key: idx for idx, key in enumerate(self.keys)}
        # setup_dota re-sorts self.keys in place; annotations are looked up by key.
        self._ann_by_key = dict(zip(self.keys, self.annotations))

    def _load_anns(self):
        self.keys = list(self.metadata.keys())
        self.annotations = []
        for key in self.keys:
            self.annotations.append(self._load_ann(key))

    def _filter_wrong_metadata(self):
        # check if #ann != #images
        metadata = deepcopy(self.metadata)
        for index in range(len(self.metadata)):
            ann = self.annotations[index]
            video_file = self.keys[index]
            frames_dir = os.path.join(
                self.root_path, 'frames', video_file, 'images')
            count_files = len(os.listdir(frames_dir))
            count_ann = len(ann['labels'])
            count_meta = self.metadata[video_file]['num_frames']
            if count_ann != count_files or count_files != count_meta \
                    or count_ann != count_meta:
                # remove wrong!
                del metadata[video_file]
                #  del self.annotations[index]
        print('removed {} videos'.format(len(self.metadata) - len(metadata)))
        self.metadata = metadata

    def _load_ann(self, key):
        ann_file = os.path.join(
            self.root_path, 'annotations', '{}.json'.format(key))
        with open(ann_file, 'r') as f:
            ann = json.load(f)
        return ann

    def __len__(self):
        return len(self.metadata)

    def _get_random_subbatch(self, count):
        if self.VCL is None:
            return 0, count
        else:
            # if video is small then VCL, return full video
            if count <= self.VCL:
                return 0, count
            max_ = count - self.VCL
            begin = randint(0, max_)
            end = begin + self.VCL
            return begin, end

    def _add_video_filler(self, frames):
        try:
            filler_count = self.VCL - len(frames)
        except TypeError:
            return frames
        if filler_count > 0:
            filler = np.full((filler_count,) + frames.shape[1:], 0)
            frames = np.concatenate((frames, filler), axis=0)
        return frames

    def read_video(self, index, sub_batch):
        """Read video frames."""
        video_file = self.keys[index]
        label = sub_batch.label

        frames_dir = os.path.join(
            self.root_path, 'frames', video_file, 'images')
        names = []
        frame_files = self._frame_files[video_file]
        for idx, name in enumerate(frame_files[sub_batch.begin:sub_batch.end]):
            # filter accident frames if it is a negative example
            if label == 1 or idx < sub_batch.a_start or \
                    idx > sub_batch.a_end:
                path = os.path.join(frames_dir, name)
                names.append(path)
        if self.letterbox is not None:
            return self._read_letterboxed(names, self._zoom_window(index, sub_batch.begin)), len(names)
        frames = np.array(list(map(read_file, names)))
        video_len_orig = len(frames)
        frames = self._add_video_filler(frames)
        return frames.astype('float32'), video_len_orig

    def _zoom_window(self, index, begin):
        """(size, row, column) of the clip's crop as fractions, or None.

        Its own random stream, so the windows and flips stay those of a run without zoom.
        """
        if self.zoom_min >= 1.0:
            return None
        rng = Random(f"{torch.initial_seed()}-{index}-{begin}")
        return rng.uniform(self.zoom_min, 1.0), rng.random(), rng.random()

    def _read_letterboxed(self, names, zoom=None):
        """pad_frames(letterbox) of the frames + filler as uint8, without the full-resolution float32 copy."""
        rows, cols = self.letterbox
        ims = list(map(read_file, names))
        if zoom is not None and ims:
            size, row, col = zoom
            h, w = ims[0].shape[:2]
            hh, ww = int(h * size), int(w * size)
            y0, x0 = int(row * (h - hh + 1)), int(col * (w - ww + 1))
            ims = [im[y0:y0 + hh, x0:x0 + ww] for im in ims]
        shape = ims[0].shape if ims else None
        if not ims or len(shape) != 3 or shape[2] == 1 or any(im.shape != shape for im in ims):
            # Unusual frames: the original path (same values, or the same error).
            frames = self._add_video_filler(np.array(ims))
            return pad_frames(self.letterbox)(frames.astype('float32')).astype(np.uint8)
        try:
            total = len(ims) + max(self.VCL - len(ims), 0)
        except TypeError:
            total = len(ims)
        out = np.zeros((total, rows, cols, shape[2]), dtype=np.uint8)
        for i, im in enumerate(ims):
            out[i] = padding(im.astype(np.float32), rows, cols, shape[2])
        return out

    def gather_info(self, index, sub_batch, video_len_orig):
        ann = self._ann_by_key[self.keys[index]]
        label = sub_batch.label
        return np.array([
            video_len_orig,
            index,  # loader position; stored as `idxs` in the eval pickles
            sub_batch.a_start,
            sub_batch.a_end,
            label,
            # min value because of reward formula
            sub_batch.a_start,
            sub_batch.a_end,
            ann['accident_id'],
            int(ann['ego_involve']),
            int(ann['night']),
            int(has_objects(ann)),
        ]).astype('float')

    def __getitem__(self, index):
        # init sub_batch
        sub_batch = AnomalySubBatch(self, index)
        # read RGB video (trimmed)
        video_data, video_len_orig = self.read_video(index, sub_batch)
        # gather info
        data_info = self.gather_info(index, sub_batch, video_len_orig)

        # pre-process
        if self.transforms['image'] is not None:
            video_data = self.transforms['image'](video_data)  # (T, C, H, W)

        if hasattr(self, 'hflipper'):
            _, video_data = self.hflipper(video_data)

        if hasattr(self, 'vflipper'):
            _, video_data = self.vflipper(video_data)

        if self.video_dtype is not None:
            video_data = video_data.to(self.video_dtype)

        return video_data, data_info


def setup_dota(Dota, cfg, num_workers=-1,
               VCL=None, phase=None, enable_val=False, video_dtype=None):
    """video_dtype: dtype of the train video samples (None keeps float32)."""
    mean = cfg.get('data_mean', [0.218, 0.220, 0.209])
    std = cfg.get('data_std', [0.277, 0.280, 0.277])
    params = {
        'input_shape': cfg.input_shape,
        'mean': mean,
        'std': std,
    }

    vertical_flip_prob = cfg.get('vertical_flip_prob', 0.)
    horizontal_flip_prob = cfg.get('horizontal_flip_prob', 0.)

    # Datasets built with letterbox=input_shape already return the pad_frames output (as uint8).
    letterbox = list(cfg.input_shape)

    #  def transf_train(x):
    transform_dict = {
        'image': transforms.Compose([
            transforms.Lambda(_frames_to_tensor),
            # [T, H, W, C] -> [T, C, H, W]
            transforms.Lambda(_thwc_to_tchw),
            transforms.Lambda(_div255),
            transforms.Normalize(params['mean'], params['std']),
            # [T, C, H, W]
        ]),
    }

    transform_dict_train = {
        'image': transforms.Compose([
            transforms.Lambda(_frames_to_tensor),
            # [T, H, W, C] -> [T, C, H, W]
            transforms.Lambda(_thwc_to_tchw),
            T.AugMix(),
            transforms.Lambda(_div255),
            transforms.Normalize(params['mean'], params['std']),
            # [T, C, H, W]
        ]),
    }

    transform_dict_to_play = {
        'image': None,
    }

    traindata_loader, testdata_loader = None, None

    # training dataset
    pin_memory_val = True
    if platform.system() == 'Windows':
        pin_memory_val = False

    # testing dataset
    if phase == 'train':
        train_data = Dota(
            cfg.data_path, 'train',
            transforms=transform_dict_train,
            VCL=VCL,
            vertical_flip_prob=vertical_flip_prob,
            horizontal_flip_prob=horizontal_flip_prob,
            letterbox=letterbox, video_dtype=video_dtype, zoom_min=cfg.get('train_zoom', 1.0))
        traindata_loader = DataLoader(
            dataset=train_data, batch_size=cfg.batch_size,
            shuffle=True, drop_last=True, num_workers=num_workers,
            pin_memory=pin_memory_val, worker_init_fn=_train_worker_init, collate_fn=_train_collate)
        print("# train set: {}".format(len(train_data)))
        cfg.update(FPS=train_data.fps)

        # Optionally also create the validation loader (for --enable_validation)
        if enable_val:
            val_data = Dota(cfg.data_path, 'val', transforms=transform_dict, letterbox=letterbox)
            # Sort descending (longest first) — the largest CUDA block is
            # allocated upfront; subsequent smaller batches reuse it.
            val_data.keys.sort(key=lambda k: val_data.metadata[k]['num_frames'], reverse=True)
            testdata_loader = DataLoader(
                dataset=val_data, batch_size=cfg.batch_size, shuffle=False,
                drop_last=False, num_workers=num_workers,
                pin_memory=pin_memory_val, collate_fn=pad_collate_videos)
            print("# val set: {}".format(len(val_data)))
    else:
        if phase == 'test':
            # validation dataset
            test_data = Dota(cfg.data_path, 'val', transforms=transform_dict, letterbox=letterbox)
            # Sort descending (longest first) — avoids CUDA allocator fragmentation
            test_data.keys.sort(key=lambda k: test_data.metadata[k]['num_frames'], reverse=True)
            testdata_loader = DataLoader(
                dataset=test_data, batch_size=cfg.batch_size, shuffle=False,
                drop_last=False, num_workers=num_workers,
                pin_memory=pin_memory_val, collate_fn=pad_collate_videos)
            print("# test set: %d" % (len(test_data)))
        elif phase == 'play':
            # validation dataset
            test_data = Dota(
                cfg.data_path, 'val',
                transforms=transform_dict_to_play)
            # Sort descending (longest first) — avoids CUDA allocator fragmentation
            test_data.keys.sort(key=lambda k: test_data.metadata[k]['num_frames'], reverse=True)
            testdata_loader = DataLoader(
                dataset=test_data, batch_size=cfg.batch_size, shuffle=False,
                drop_last=False, num_workers=num_workers,
                pin_memory=pin_memory_val, collate_fn=pad_collate_videos)
            print("# test set: %d" % (len(test_data)))
        cfg.update(FPS=test_data.fps)

    return traindata_loader, testdata_loader

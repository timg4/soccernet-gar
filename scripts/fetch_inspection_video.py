"""Retrieve one explicitly requested train video from its pinned native TAR.

Seek/range reads avoid downloading the complete video release. Protected media
remain outside source control. No test/valid media or model inference is used.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
import tarfile

from prepare_tracking_run import sha256

REPO = 'OpenSportsLab/SoccerNet-GAR'
REVISION = 'f277480ea5fc1f7bc24270af1656edf60a8d2b36'


def fetch(output: Path, tracking_manifest: Path, inspection_export: Path, sample_id: str):
    from huggingface_hub import HfFileSystem, hf_hub_download
    import pyarrow.parquet as pq
    import cv2
    if not re.fullmatch(r'train_[0-9]{6}', sample_id):
        raise ValueError('Only an explicitly selected official training sample is allowed')
    if output.exists():
        raise ValueError('Refusing to overwrite an inspection video export')
    tracking = next(r for r in json.loads(tracking_manifest.read_text())['data'] if r['id'] == sample_id)
    inspection = next(r for r in json.loads(inspection_export.read_text())['clips'] if r['id'] == sample_id)
    paths = {name: Path(hf_hub_download(REPO, f'train/{name}.parquet', repo_type='dataset',
                                      revision=REVISION, token=True))
             for name in ['metadata', 'shard_manifest']}
    metadata = [r for r in pq.read_table(paths['metadata']).to_pylist() if r['sample_id'] == sample_id]
    entries = [r for r in pq.read_table(paths['shard_manifest']).to_pylist() if r['sample_id'] == sample_id]
    if len(metadata) != 1 or len(entries) != 1:
        raise ValueError('Ambiguous sample metadata')
    row, entry = metadata[0], entries[0]
    payload = json.loads(row['sample_payload'])
    if payload['id'] != sample_id or payload['labels'] != tracking['labels']:
        raise ValueError('Tracking/video identity or label differs')
    for key in ['game_id', 'position_ms', 'team']:
        if payload['metadata'][key] != tracking['metadata'][key]:
            raise ValueError('Tracking/video event metadata differs')
    conversion = payload['metadata']['conversion']
    if not conversion['alignment']['passed']:
        raise ValueError('Published temporal alignment check failed')
    if entry['input_type'] != 'video' or entry['status'] != 'ok' or entry['shard_name'] != row['shard_name']:
        raise ValueError('Invalid media reference')
    member_name = entry['wds_member']
    shard = 'train/shards/' + entry['shard_name']
    fs = HfFileSystem(token=True)
    remote_path = f'datasets/{REPO}@{REVISION}/{shard}'
    output.mkdir(parents=True, exist_ok=False)
    video = output / f'{sample_id}.mp4'
    inspected = 0
    with fs.open(remote_path, 'rb', block_size=65536, cache_type='readahead') as remote:
        with tarfile.open(fileobj=remote, mode='r:') as archive:
            for member in archive:
                inspected += 1
                if inspected > 2000:
                    raise ValueError('Unexpectedly many members in selected shard')
                if member.name != member_name:
                    continue
                if not member.isfile() or not 0 < member.size <= 32*1024*1024:
                    raise ValueError('Unexpected native clip size or type')
                stream = archive.extractfile(member)
                if stream is None:
                    raise ValueError('Cannot read selected video')
                contents = stream.read(member.size+1)
                if len(contents) != member.size:
                    raise ValueError('Incomplete member')
                video.write_bytes(contents)
                break
            else:
                raise ValueError('Requested video absent from pinned shard')
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError('OpenCV cannot decode native video')
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = 0
    selected = []
    desired = {0, 45, 54, 63, 72, 81, 90, 99, 108, 117, 126, 135, 143}
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frames in desired:
            image = output / f'frame-{frames:03d}.jpg'
            if not cv2.imwrite(str(image), frame, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise RuntimeError('Cannot write inspection frame')
            selected.append({'video_frame_index': frames, 'path': image.name})
        frames += 1
    cap.release()
    native = conversion['clip']
    if frames != native['frame_count'] or abs(fps - payload['inputs'][0]['fps']) > .01:
        raise RuntimeError('Native decoding disagrees with pinned metadata')
    times = native['sampled_timestamps']
    tracking_times = [r['time_ms'] for r in inspection['frames']]
    available = [(i,t) for i,t in enumerate(tracking_times) if t is not None]
    if not available:
        raise ValueError('No original tracking timestamps available to check alignment')
    anchor_i, anchor_t = available[0]
    max_difference = max(abs((t-anchor_t)/1000-(times[i]-times[anchor_i])) for i,t in available)
    if len(times) != 16 or max_difference > .002:
        raise ValueError('Tracking/video sampled times do not align')
    # Matching relative intervals cannot detect a constant temporal shift.
    # Also audit the absolute source clock, using the publisher's PTS origin.
    source_origin = Fraction(conversion['source_video']['start_pts']) * Fraction(conversion['source_video']['time_base'])
    video_source_start = float(Fraction(native['source_start_pts']) * Fraction(native['source_time_base']) - source_origin)
    action_in_video = payload['metadata']['position_ms']/1000 - video_source_start
    if abs(action_in_video-conversion['alignment']['action_offset_seconds']) > .00001:
        raise ValueError('Source clock calculation does not reproduce published event offset')
    absolute_offsets = [t/1000-video_source_start-times[i] for i,t in available]
    report = {'sample_id': sample_id, 'source_repo': REPO, 'source_revision': REVISION,
              'source_split': 'train', 'shard': shard, 'member': member_name,
              'native_file': video.name, 'native_bytes': video.stat().st_size,
              'native_sha256': sha256(video), 'members_inspected': inspected,
              'transport': 'seek/range reads from one uncompressed TAR, 64-KiB readahead',
              'native_decoding_passed': True, 'decoded_frames': frames, 'fps': fps,
              'duration_seconds': native['duration_seconds'], 'width': native['width'], 'height': native['height'],
              'tracking_frame_video_times': times,
              'tracking_frame_video_frame_indices': [i-conversion['clip']['start_frame'] for i in conversion['sampled_frame_indices']],
              'max_sampled_time_difference_seconds': max_difference,
              'absolute_source_clock_offsets_seconds': absolute_offsets,
              'absolute_source_clock_within_one_frame': max(abs(x) for x in absolute_offsets) <= 1/fps+.002,
              'independent_geometric_correspondence_verified': False,
              'validation_scope': 'Published pairing, byte identity, decoding, relative intervals and source clocks; not an independent check that visible objects match the estimated coordinates.',
              'published_alignment': conversion['alignment'],
              'selected_native_frames': selected, 'metadata_sha256': sha256(paths['metadata']),
              'shard_manifest_sha256': sha256(paths['shard_manifest']),
              'script_sha256': sha256(Path(__file__)), 'official_test_used': False,
              'official_validation_used': False, 'synthetic_frames': False}
    (output / 'video-check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tracking-manifest', type=Path, required=True)
    p.add_argument('--inspection-export', type=Path, required=True)
    p.add_argument('--sample-id', required=True)
    a = p.parse_args()
    fetch(a.output, a.tracking_manifest, a.inspection_export, a.sample_id)

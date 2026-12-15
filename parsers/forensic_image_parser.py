"""Read-only forensic image inventory/extraction for AVERA.

Optional dependencies: pytsk3 (RAW/DD/IMG filesystem parsing), pyewf (E01/EWF).
This module does not acquire physical devices, carve unallocated space, or
interpret proprietary/encrypted filesystems. Treat extracted files as derived evidence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any
import hashlib
import json
import os
import re


@dataclass
class Artifact:
    path: str
    size: int
    inode: int | None
    kind: str
    source_image: str
    partition_offset: int
    deleted: bool = False


def sha256_file(path: str | Path, chunk: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(chunk), b''):
            digest.update(block)
    return digest.hexdigest()


def classify(name: str) -> str:
    suffix = Path(name).suffix.lower()
    return ({'.db':'sqlite', '.sqlite':'sqlite', '.sqlite3':'sqlite',
             '.txt':'text_or_flight_log', '.dat':'binary_or_flight_log',
             '.csv':'telemetry_candidate', '.json':'structured_data',
             '.jpg':'image', '.jpeg':'image', '.dng':'image',
             '.mp4':'video', '.mov':'video', '.srt':'subtitle_or_telemetry'}
            .get(suffix, 'other'))


def _load_tsk():
    try:
        import pytsk3
    except ImportError as exc:
        raise RuntimeError('Install optional dependency pytsk3 to read forensic images') from exc
    return pytsk3


def _open_image(path: Path):
    tsk = _load_tsk()
    if path.suffix.lower() not in ('.e01', '.ex01'):
        return tsk.Img_Info(str(path)), None
    try:
        import pyewf
    except ImportError as exc:
        raise RuntimeError('E01/EWF support requires optional pyewf and pytsk3') from exc
    segments = pyewf.glob(str(path))
    handle = pyewf.handle()
    handle.open(segments)
    class EWFImage(tsk.Img_Info):
        def __init__(self, ewf):
            self.ewf = ewf
            super().__init__(url='', type=tsk.TSK_IMG_TYPE_EXTERNAL)
        def close(self):
            self.ewf.close()
        def read(self, offset, size):
            self.ewf.seek(offset)
            return self.ewf.read(size)
        def get_size(self):
            return self.ewf.get_media_size()
    return EWFImage(handle), handle


def _partitions(tsk: Any, image: Any):
    try:
        volume = tsk.Volume_Info(image)
        offsets = []
        for part in volume:
            if int(part.len) <= 0 or 'Unallocated' in str(part.desc):
                continue
            offset = int(part.start) * int(volume.info.block_size)
            try:
                tsk.FS_Info(image, offset=offset)
                offsets.append(offset)
            except (OSError, RuntimeError, IOError):
                pass
        return list(dict.fromkeys(offsets))
    except (OSError, RuntimeError, IOError):
        try:
            tsk.FS_Info(image, offset=0)
            return [0]
        except (OSError, RuntimeError, IOError):
            return []


def _walk(fs: Any, image_name: str, offset: int, max_files: int):
    artifacts: list[Artifact] = []
    pending = [('/', 0)]
    visited = set()
    while pending and len(artifacts) < max_files:
        folder, depth = pending.pop()
        if depth > 32 or folder in visited:
            continue
        visited.add(folder)
        try:
            directory = fs.open_dir(path=folder)
        except (OSError, RuntimeError, IOError):
            continue
        for entry in directory:
            if len(artifacts) >= max_files:
                break
            try:
                name = entry.info.name.name.decode('utf-8', errors='replace')
                if name in ('.', '..') or not entry.info.meta:
                    continue
                meta = entry.info.meta
                full_path = str(PurePosixPath(folder) / name)
                if meta.type == _load_tsk().TSK_FS_META_TYPE_DIR:
                    pending.append((full_path, depth + 1))
                elif meta.type == _load_tsk().TSK_FS_META_TYPE_REG:
                    artifacts.append(Artifact(full_path, int(meta.size), int(meta.addr),
                                              classify(name), image_name, offset))
            except (AttributeError, ValueError, OSError):
                continue
    return artifacts, bool(pending or len(artifacts) >= max_files)


def inventory(image_path: str | Path, max_files: int = 20000) -> dict:
    """Inventory allocated files only. Does not modify source image."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    tsk = _load_tsk()
    img, handle = _open_image(path)
    try:
        offsets = _partitions(tsk, img)
        files = []
        truncated = False
        for offset in offsets:
            fs = tsk.FS_Info(img, offset=offset)
            found, partial = _walk(fs, path.name, offset, max_files - len(files))
            files.extend(asdict(a) for a in found)
            truncated |= partial
            if len(files) >= max_files:
                truncated = True
                break
        return {'image': str(path), 'image_sha256': sha256_file(path),
                'filesystem_offsets_bytes': offsets, 'artifacts': files,
                'truncated': truncated,
                'limitations': ['Allocated files only; no deleted-file recovery or carving',
                                'Encrypted/proprietary filesystems may not be readable',
                                'An E01 hash here hashes the container segments only if a single segment is provided']}
    finally:
        try:
            img.close()
        except (AttributeError, OSError):
            pass
        if handle is not None:
            try: handle.close()
            except OSError: pass


def extract(image_path: str | Path, artifact: dict, output_dir: str | Path,
            max_bytes: int = 512 * 1024 * 1024) -> dict:
    """Extract one inventoried allocated file, streaming in bounded chunks."""
    path = Path(image_path)
    if Path(artifact['source_image']).name != path.name:
        raise ValueError('Artifact source image does not match selected image')
    expected_image_hash = artifact.get('image_sha256')
    if expected_image_hash:
        if sha256_file(path) != expected_image_hash:
            raise ValueError(
                'Source image SHA-256 differs from inventory baseline'
            )

    size = int(artifact['size'])
    if size < 0 or size > max_bytes:
        raise ValueError('Artifact exceeds configured extraction limit')
    inode = int(artifact['inode'])
    offset = int(artifact['partition_offset'])
    tsk = _load_tsk()
    img, handle = _open_image(path)
    try:
        fs = tsk.FS_Info(img, offset=offset)
        source = fs.open_meta(inode=inode)
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        # Stable safe filename; preserve original forensic path in returned manifest.
        safe = re.sub(r'[^A-Za-z0-9._-]', '_', Path(artifact['path']).name)[:100] or 'artifact'
        target = destination / f'{offset}_{inode}_{safe}'
        if target.exists():
            raise FileExistsError(target)
        digest = hashlib.sha256()
        try:
            with target.open('xb') as out:
                for position in range(0, size, 1024 * 1024):
                    requested = min(1024 * 1024, size - position)
                    data = source.read_random(position, requested)
                    if len(data) != requested:
                        raise IOError('Incomplete artifact read')
                    out.write(data)
                    digest.update(data)

            if target.stat().st_size != size:
                raise IOError('Extracted file size mismatch')

        except Exception:
            target.unlink(missing_ok=True)
            raise

        return {'source_image': str(path), 'source_path': artifact['path'],
                'partition_offset': offset, 'inode': inode, 'output_path': str(target),
                'size': size, 'sha256': digest.hexdigest()}
    finally:
        try: img.close()
        except (AttributeError, OSError): pass
        if handle is not None:
            try: handle.close()
            except OSError: pass


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Inventory a drone forensic storage image (read-only)')
    parser.add_argument('image')
    parser.add_argument('--max-files', type=int, default=20000)
    parser.add_argument('--output', help='Write inventory JSON to this path')
    args = parser.parse_args()
    result = inventory(args.image, args.max_files)
    content = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(content)
        print(f"Wrote {len(result['artifacts'])} records to {args.output}")
    else:
        print(content)

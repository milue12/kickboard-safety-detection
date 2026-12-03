from pathlib import Path
from collections import defaultdict
import bisect
import json
import shutil
import zipfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = (
    PROJECT_ROOT
    / "data/02_selected/target_manifest_clean.jsonl"
)
PARTS_ROOT = Path(
    PROJECT_ROOT / "data/01_extracted"
)
OUTPUT_DIR = Path(
    PROJECT_ROOT / "data/02_selected_images"
)


class SplitZipReader:
    def __init__(self, paths):
        self.paths = paths
        self.sizes = [path.stat().st_size for path in paths]
        self.starts = []

        total = 0
        for size in self.sizes:
            self.starts.append(total)
            total += size

        self.total = total
        self.pos = 0
        self.handle = None
        self.part_index = None

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence == 0:
            new_pos = offset
        elif whence == 1:
            new_pos = self.pos + offset
        elif whence == 2:
            new_pos = self.total + offset
        else:
            raise ValueError("invalid whence")

        if new_pos < 0:
            raise ValueError("negative seek position")

        self.pos = new_pos
        return self.pos

    def read(self, size=-1):
        if self.pos >= self.total:
            return b""

        if size is None or size < 0:
            size = self.total - self.pos
        else:
            size = min(size, self.total - self.pos)

        output = bytearray()

        while size > 0:
            index = bisect.bisect_right(self.starts, self.pos) - 1
            offset = self.pos - self.starts[index]

            if self.part_index != index:
                if self.handle:
                    self.handle.close()

                self.handle = self.paths[index].open("rb")
                self.part_index = index

            self.handle.seek(offset)

            chunk_size = min(
                size,
                self.sizes[index] - offset
            )
            chunk = self.handle.read(chunk_size)

            if not chunk:
                break

            output.extend(chunk)
            self.pos += len(chunk)
            size -= len(chunk)

        return bytes(output)

    def close(self):
        if self.handle:
            self.handle.close()


def load_targets():
    targets = {}

    with MANIFEST_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            image_path = row["image_path"]
            basename = Path(image_path).name

            if basename in targets:
                raise RuntimeError(
                    f"매니페스트 파일명 중복: {basename}"
                )

            targets[basename] = image_path

    return targets


def main():
    targets = load_targets()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    found = set()
    ts_counts = defaultdict(int)

    print(f"대상 이미지: {len(targets):,}장")

    for ts_number in range(1, 5):
        ts_name = f"TS{ts_number}"
        parts_dir = PARTS_ROOT / f"{ts_name}_parts"

        parts = sorted(
            parts_dir.glob(f"{ts_name}.zip.part*"),
            key=lambda path: int(
                path.name.rsplit("part", 1)[1]
            )
        )

        if not parts:
            raise FileNotFoundError(
                f"분할 조각 없음: {parts_dir}"
            )

        reader = SplitZipReader(parts)

        try:
            with zipfile.ZipFile(reader) as archive:
                for info in archive.infolist():
                    if info.is_dir():
                        continue

                    basename = Path(info.filename).name

                    if basename not in targets:
                        continue

                    if basename in found:
                        raise RuntimeError(
                            f"ZIP 내 대상 파일명 중복: {basename}"
                        )

                    output_path = OUTPUT_DIR / basename

                    with archive.open(info) as source:
                        with output_path.open("wb") as destination:
                            shutil.copyfileobj(
                                source,
                                destination,
                                length=1024 * 1024
                            )

                    if output_path.stat().st_size != info.file_size:
                        raise RuntimeError(
                            f"크기 불일치: {basename}"
                        )

                    found.add(basename)
                    ts_counts[ts_name] += 1

                    if len(found) % 1000 == 0:
                        print(
                            f"진행: {len(found):,}"
                            f"/{len(targets):,}"
                        )
        finally:
            reader.close()

        print(
            f"{ts_name} 완료: "
            f"{ts_counts[ts_name]:,}장"
        )

    missing = set(targets) - found

    print()
    print(f"전체 추출: {len(found):,}장")
    print(f"누락: {len(missing):,}장")

    if missing:
        missing_path = OUTPUT_DIR / "missing_basenames.txt"
        missing_path.write_text(
            "\n".join(sorted(missing)),
            encoding="utf-8"
        )
        raise RuntimeError(
            f"누락 목록 저장: {missing_path}"
        )


if __name__ == "__main__":
    main()

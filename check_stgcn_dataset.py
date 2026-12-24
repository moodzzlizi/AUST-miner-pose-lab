
from pathlib import Path
from collections import Counter
import re

# ==========================================
# 修改为你的数据集实际路径
# ==========================================
DATASET_ROOT = Path(r"D:\kuangshan\miner_behavior _data2023_yolo")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 如果有 data.yaml，会尝试读取类别名称
def read_yaml_names(root):
    yaml_files = list(root.glob("*.yaml")) + list(root.glob("*.yml"))

    for file in yaml_files:
        try:
            text = file.read_text(encoding="utf-8-sig")
            match = re.search(
                r"(?ms)^names\s*:\s*(?:\n((?:[ \t]+.*\n?)+)|(\[[^\]]*\]))",
                text
            )
            if not match:
                continue

            block = match.group(1)
            inline = match.group(2)

            if inline:
                names = re.findall(r"""['"]([^'"]+)['"]""", inline)
                if names:
                    return dict(enumerate(names))

            if block:
                result = {}
                for line in block.splitlines():
                    item = re.match(r"\s*(\d+)\s*:\s*(.+)", line)
                    if item:
                        result[int(item.group(1))] = (
                            item.group(2).strip().strip("'\"")
                        )
                if result:
                    return result

        except Exception as e:
            print("读取 YAML 失败：", e)

    return {}


def find_split_dirs(root, split):
    image_dir = root / "images" / split
    label_dir = root / "labels" / split

    return image_dir, label_dir


def main():
    print("=" * 60)
    print("DsLMF+ YOLO 数据集 ST-GCN 可用性检查")
    print("=" * 60)

    print("\n数据集路径：", DATASET_ROOT)

    if not DATASET_ROOT.exists():
        print("\n[错误] 数据集路径不存在！")
        print("请检查 DATASET_ROOT 是否填写正确。")
        return

    class_names = read_yaml_names(DATASET_ROOT)

    total_images = 0
    total_labels = 0
    total_instances = 0
    total_missing_labels = 0
    total_missing_images = 0
    total_bad_lines = 0

    all_class_counts = Counter()
    sequence_candidates = []

    for split in ["train", "val", "test"]:
        image_dir, label_dir = find_split_dirs(DATASET_ROOT, split)

        if not image_dir.exists() and not label_dir.exists():
            continue

        print(f"\n{'=' * 50}")
        print(f"{split.upper()} 数据集检查")
        print("=" * 50)

        if not image_dir.exists():
            print("[警告] 图片目录不存在：", image_dir)
            images = []
        else:
            images = [
                p for p in image_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            ]

        if not label_dir.exists():
            print("[警告] 标签目录不存在：", label_dir)
            labels = []
        else:
            labels = list(label_dir.rglob("*.txt"))

        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}

        missing_labels = image_stems - label_stems
        missing_images = label_stems - image_stems

        print("图片数量：", len(images))
        print("标签文件数量：", len(labels))
        print("缺少标签的图片：", len(missing_labels))
        print("没有对应图片的标签：", len(missing_images))

        total_images += len(images)
        total_labels += len(labels)
        total_missing_labels += len(missing_labels)
        total_missing_images += len(missing_images)

        split_counts = Counter()
        instance_count = 0
        bad_lines = 0

        for label_file in labels:
            try:
                lines = label_file.read_text(
                    encoding="utf-8-sig"
                ).splitlines()

                for line in lines:
                    parts = line.strip().split()

                    if not parts:
                        continue

                    if len(parts) != 5:
                        bad_lines += 1
                        continue

                    try:
                        class_id = int(float(parts[0]))
                        x, y, w, h = map(float, parts[1:])

                        if not all(map(
                            lambda v: v == v and abs(v) != float("inf"),
                            [x, y, w, h]
                        )):
                            bad_lines += 1
                            continue

                        if not (0 <= x <= 1 and 0 <= y <= 1
                                and 0 < w <= 1 and 0 < h <= 1):
                            bad_lines += 1
                            continue

                        split_counts[class_id] += 1
                        all_class_counts[class_id] += 1
                        instance_count += 1

                    except ValueError:
                        bad_lines += 1

            except Exception as e:
                print("读取失败：", label_file.name, e)

        print("有效标注实例数：", instance_count)
        print("异常标注行数：", bad_lines)

        for class_id, count in sorted(split_counts.items()):
            name = class_names.get(
                class_id, f"类别ID_{class_id}"
            )
            print(f"类别 {class_id} ({name}): {count}")

        total_instances += instance_count
        total_bad_lines += bad_lines

        # 文件名线索：仅用于发现可能的帧编号
        for p in images[:30]:
            if re.search(r"\d{3,}", p.stem):
                sequence_candidates.append(p.name)

    print("\n" + "=" * 60)
    print("全数据集汇总")
    print("=" * 60)

    print("总图片数：", total_images)
    print("总标签文件数：", total_labels)
    print("总标注实例数：", total_instances)
    print("缺少标签的图片数：", total_missing_labels)
    print("无对应图片的标签数：", total_missing_images)
    print("异常标注行数：", total_bad_lines)

    print("\n所有类别实例统计：")
    for class_id, count in sorted(all_class_counts.items()):
        name = class_names.get(
            class_id, f"类别ID_{class_id}"
        )
        print(f"{class_id}: {name} -> {count}")

    print("\n可能包含数字编号的图片文件名示例：")
    for name in sequence_candidates[:15]:
        print(name)

    print("\n" + "=" * 60)
    print("ST-GCN 初步判断")
    print("=" * 60)

    if total_images == 0:
        print("[失败] 没有找到图片，请检查目录结构。")
    elif total_instances == 0:
        print("[失败] 没有读取到有效 YOLO 标注。")
    else:
        print("[通过] 找到了图片和 YOLO 行为标注。")
        print("[待确认] 是否存在连续视频帧。")
        print("[待确认] 是否能关联连续帧中的同一个矿工。")
        print("[待确认] 是否有对应人物的连续行为标签。")
        print("\n仅凭 YOLO 图片和标签，不能确认可以直接训练 ST-GCN。")

    print("\n检查完成！")


if __name__ == "__main__":
    main()

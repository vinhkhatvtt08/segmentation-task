import cv2
import os

# ===== Thư mục =====
input_dir = "segment/masks"
output_dir = "segment/masks_aug"

os.makedirs(output_dir, exist_ok=True)

# Định dạng ảnh
img_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

for filename in os.listdir(input_dir):
    if not filename.lower().endswith(img_exts):
        continue

    input_path = os.path.join(input_dir, filename)
    img = cv2.imread(input_path)

    if img is None:
        print(f"❌ Không đọc được {filename}")
        continue

    name, ext = os.path.splitext(filename)

    # ===== 1. Xoay 90 độ ngược chiều kim đồng hồ =====
    rot_90 = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cv2.imwrite(
        os.path.join(output_dir, f"{name}_rot90CCW_mask{ext}"),
        rot_90
    )

    # ===== 1b. Xoay 90 độ cùng chiều kim đồng hồ =====
    rot_90_cw = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(
        os.path.join(output_dir, f"{name}_rot90CW_mask{ext}"),
        rot_90_cw
    )

    # ===== 2. Lật ngang =====
    flip_h = cv2.flip(img, 1)
    cv2.imwrite(
        os.path.join(output_dir, f"{name}_flipH_mask{ext}"),
        flip_h
    )

    # ===== 3. Xoay 180 độ =====
    rot_180 = cv2.rotate(img, cv2.ROTATE_180)
    cv2.imwrite(
        os.path.join(output_dir, f"{name}_rot180_mask{ext}"),
        rot_180
    )

    # ===== 4. Lật dọc =====
    flip_v = cv2.flip(img, 0)
    cv2.imwrite(
        os.path.join(output_dir, f"{name}_flipV_mask{ext}"),
        flip_v
    )

    print(f"✅ Augmented: {filename}")

print("🎉 Hoàn thành augmentation!")
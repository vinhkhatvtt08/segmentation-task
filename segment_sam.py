'''import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamPredictor

# ==== 1 Load model SAM ====
sam_checkpoint = "sam_vit_l_0b3195.pth"
model_type = "vit_l"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Đang chạy trên: {device}")

sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
predictor = SamPredictor(sam)

# ==== 2 Đọc ảnh ====
image_path = "1.OK/190.png"
image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError(f"Không tìm thấy ảnh: {image_path}")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
predictor.set_image(image_rgb)

# ==== 3 Chọn vùng “crew” bằng click matplotlib ====
points = []

def onclick(event):
    if event.xdata is not None and event.ydata is not None:
        x, y = int(event.xdata), int(event.ydata)
        points.append((x, y))
        print(f"→ Click tại ({x}, {y})")
        plt.scatter(x, y, color='red', s=40)
        plt.draw()

fig, ax = plt.subplots(figsize=(10, 8))
ax.imshow(image_rgb)
ax.set_title("Click vào crew (vít/đinh)")
cid = fig.canvas.mpl_connect('button_press_event', onclick)

plt.show(block=True)  # đợi người dùng click và ENTER

if not points:
    raise ValueError(" Bạn chưa chọn điểm nào!")

# ==== 4 Sinh mask từ điểm click ====
input_points = np.array(points)
input_labels = np.ones(len(points))  # 1 = vật thể

masks, scores, logits = predictor.predict(
    point_coords=input_points,
    point_labels=input_labels,
    multimask_output=True,
)

best_mask = masks[np.argmax(scores)]

# ==== 5 Hiển thị kết quả ====
plt.figure(figsize=(10, 8))
plt.imshow(image_rgb)
plt.imshow(best_mask, alpha=0.6)
plt.title("Mask Crew (Vít/Đinh)")
plt.axis('off')
plt.show()'''

import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamPredictor

# ==== 1 Cấu hình ====
input_dir = "cropped_OK"          # thư mục ảnh đầu vào
output_dir = "OK_mask_crew"    # nơi lưu mask (định dạng CamVid)
os.makedirs(output_dir, exist_ok=True)

sam_checkpoint = "sam_vit_l_0b3195.pth"
model_type = "vit_l"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Đang chạy trên: {device}")

# ==== 2 Load model SAM ====
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
predictor = SamPredictor(sam)

# ==== 3 Lặp qua ảnh trong thư mục ====
image_files = sorted([
    f for f in os.listdir(input_dir)
    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
])

if not image_files:
    raise FileNotFoundError(f" Không tìm thấy ảnh trong thư mục {input_dir}")

for img_name in image_files:
    img_path = os.path.join(input_dir, img_name)
    print(f"\n Xử lý ảnh: {img_name}")

    # ---- Đọc và hiển thị ảnh ----
    image = cv2.imread(img_path)
    if image is None:
        print(f" Bỏ qua {img_name} (không đọc được)")
        continue

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    predictor.set_image(image_rgb)

    # ---- Người dùng click chọn điểm ----
    points = []

    def onclick(event):
        if event.xdata is not None and event.ydata is not None:
            x, y = int(event.xdata), int(event.ydata)
            points.append((x, y))
            print(f"→ Click tại ({x}, {y})")
            plt.scatter(x, y, color='red', s=40)
            plt.draw()

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(image_rgb)
    ax.set_title(f"Ảnh: {img_name}\nClick vào crew (vít/đinh), rồi đóng cửa sổ khi xong.")
    cid = fig.canvas.mpl_connect('button_press_event', onclick)
    plt.show(block=True)

    if not points:
        print(" Không chọn điểm nào, bỏ qua ảnh này.")
        continue

    # ---- Sinh mask từ điểm click ----
    input_points = np.array(points)
    input_labels = np.ones(len(points))  # 1 = positive (crew)
    masks, scores, logits = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        multimask_output=True,
    )
    best_mask = masks[np.argmax(scores)]

    # ---- Lưu mask theo CamVid ID (crew = 1, nền = 0) ----
    mask_camvid = (best_mask.astype(np.uint8)) * 1  # id=1 cho crew
    mask_save_path = os.path.join(output_dir, os.path.splitext(img_name)[0] + ".png")
    cv2.imwrite(mask_save_path, mask_camvid)
    print(f" Đã lưu mask: {mask_save_path}")

    # ---- Hiển thị kết quả ----
    overlay = image_rgb.copy()
    overlay[best_mask > 0] = [255, 255, 0]
    plt.figure(figsize=(10, 8))
    plt.imshow(overlay)
    plt.title(f"Mask Crew (Vít/Đinh) — {img_name}")
    plt.axis('off')
    plt.show()

print("\n Hoàn tất tất cả ảnh!")




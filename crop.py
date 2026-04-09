import os
import cv2
import matplotlib.pyplot as plt
import numpy as np

# ==== 1 Cấu hình thư mục ====
input_dir = "untitled/images"          # Thư mục chứa ảnh gốc
output_dir = "untitled/images_crop"   # Thư mục lưu ảnh sau khi crop
os.makedirs(output_dir, exist_ok=True)


# anh cam doi dien
x = 300      # Tọa độ x (góc trên bên trái)
y = 0      # Tọa độ y
w = 2500     # Chiều rộng vùng crop
h = 3648     # Chiều cao vùng crop'''


'''# anh cam ngang
x = 600      # Tọa độ x (góc trên bên trái)
y = 4200      # Tọa độ y
w = 3200     # Chiều rộng vùng crop
h = 1800     # Chiều cao vùng crop'''

'''# anh cam mono
x = 400      # Tọa độ x (góc trên bên trái)
y = 0      # Tọa độ y
w = 2700     # Chiều rộng vùng crop
h = 2700     # Chiều cao vùng crop'''

# ==== 3 Lặp qua từng ảnh ====
image_files = sorted([
    f for f in os.listdir(input_dir)
    if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
])

if not image_files:
    print(f" Không tìm thấy ảnh trong thư mục: {input_dir}")
else:
    print(f" Tìm thấy {len(image_files)} ảnh trong {input_dir}")

for i, img_name in enumerate(image_files, start=1):
    img_path = os.path.join(input_dir, img_name)
    image = cv2.imread(img_path)

    if image is None:
        print(f" Bỏ qua: {img_name} (không đọc được)")
        continue

    height, width = image.shape[:2]

    # ==== Kiểm tra vùng crop hợp lệ ====
    if x < 0 or y < 0 or x + w > width or y + h > height:
        print(f" Ảnh {img_name} bị vượt giới hạn crop ({width}x{height}), bỏ qua.")
        continue

    # ==== Crop ====
    cropped_image = image[y:y + h, x:x + w]

    # ==== Lưu ảnh crop ====
    save_path = os.path.join(output_dir, img_name)
    cv2.imwrite(save_path, cropped_image)

    print(f" [{i}/{len(image_files)}] Đã crop & lưu: {save_path}")

print("\n Hoàn tất crop tất cả ảnh!")

# ==== 4 (Tùy chọn) Hiển thị thử một ảnh đầu tiên ====
test_img = cv2.imread(os.path.join(output_dir, image_files[0]))
test_img_rgb = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(10, 8))
plt.imshow(test_img_rgb)
plt.title("Ảnh mẫu sau khi crop")
plt.axis('off')
plt.show()

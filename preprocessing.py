import cv2
import os
import matplotlib.pyplot as plt

# Konfigurasi Folder
folder_input = 'dataset'
folder_output = 'hasil_preprocessing'

# Buat folder output
if not os.path.exists(folder_output):
    os.makedirs(folder_output)

# Ambil daftar file gambar ('.jpg', '.jpeg', '.png', '.tif', '.tiff')
daftar_file = [f for f in os.listdir(folder_input) 
               if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff'))]

print(f"Ditemukan {len(daftar_file)} citra untuk diproses.")

# Proses setiap citra
for i, nama_file in enumerate(daftar_file):
    path_input = os.path.join(folder_input, nama_file)
    img = cv2.imread(path_input)
    
    if img is None:
        print(f"Gagal membaca {nama_file}")
        continue
    
    # LANGKAH 1: Grayscale
    if len(img.shape) == 3:
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        img_gray = img
    
    # langkah ke 2: Noise Reduction (Median Blur)
    img_blur = cv2.medianBlur(img_gray, 5)
    
    # Langkh 3: Otsu Thresholding
    ret, img_bin = cv2.threshold(img_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # keempat: Tampilkan perbandingan (5 gambar pertama)
    if i < 5:
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.title(f"Asli: {nama_file}")
        plt.imshow(img_gray, cmap='gray')
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.title(f"Hasil Biner (Threshold={ret:.2f})")
        plt.imshow(img_bin, cmap='gray')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()
    
    # Simpan hasil (tetap sebagai .tif atau ubah ke .png)
    nama_baru = nama_file.replace('.tif', '.png').replace('.tiff', '.png')
    path_output = os.path.join(folder_output, f"processed_{nama_baru}")
    cv2.imwrite(path_output, img_bin)
    
    print(f"Proses {i+1}/{len(daftar_file)}: {nama_file} -> Selesai")

print("\nSemua citra berhasil diproses!")
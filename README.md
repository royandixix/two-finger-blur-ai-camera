# Two Finger Blur AI Camera

Two Finger Blur AI Camera adalah aplikasi kamera realtime berbasis Python yang menggunakan OpenCV dan MediaPipe untuk mendeteksi wajah, tangan, pose dua jari, serta menambahkan efek blur otomatis dan bola interaktif yang bisa dipukul menggunakan jari.

Project ini dibuat tanpa HTML, tanpa Bootstrap, dan tanpa Flask. Program langsung membuka kamera laptop melalui OpenCV.

## Fitur Utama

* Kamera realtime langsung dari Python
* Deteksi tangan menggunakan MediaPipe Hands
* Deteksi wajah menggunakan MediaPipe Face Detection
* Deteksi detail wajah menggunakan MediaPipe Face Mesh
* Label validasi jari:

  * Jempol
  * Telunjuk
  * Tengah
  * Manis
  * Kelingking
* Label validasi wajah:

  * Wajah
  * Mata kiri
  * Mata kanan
  * Hidung
  * Mulut
* Deteksi pose dua jari
* Blur otomatis pada wajah dan tangan saat pose dua jari terdeteksi
* Bola interaktif yang bisa dipukul menggunakan jari atau telapak tangan
* Mendukung lebih dari satu tangan, sehingga dua orang bisa ikut memainkan bola
* Screenshot kamera dengan tombol `S`
* Keluar dari program dengan tombol `Q` atau `ESC`

## Teknologi yang Digunakan

* Python
* OpenCV
* MediaPipe
* NumPy

## Struktur Project

```text
two-finger-blur-ai-camera/
├── main.py
├── requirements.txt
├── screenshots/
└── README.md
```

## Kebutuhan Sistem

Project ini disarankan dijalankan menggunakan:

* macOS
* MacBook dengan kamera aktif
* Python 3.12
* Terminal, VS Code, atau aplikasi Python yang sudah diberi izin akses kamera

## Instalasi

Clone repository:

```bash
git clone https://github.com/USERNAME/two-finger-blur-ai-camera.git
```

Masuk ke folder project:

```bash
cd two-finger-blur-ai-camera
```

Buat virtual environment:

```bash
python3.12 -m venv venv
```

Aktifkan virtual environment:

```bash
source venv/bin/activate
```

Install dependency:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Jalankan program:

```bash
python main.py
```

## Isi File requirements.txt

```txt
opencv-python==4.11.0.86
mediapipe==0.10.21
numpy>=1.26.0,<2.0.0
```

## Cara Menggunakan

Setelah program dijalankan, kamera akan langsung terbuka di window OpenCV.

Kontrol:

```text
Q / ESC : Keluar dari program
S       : Screenshot hasil kamera
```

Cara menggunakan fitur blur:

1. Arahkan tangan ke kamera.
2. Tunjukkan pose dua jari, yaitu telunjuk dan jari tengah terbuka.
3. Program akan mendeteksi pose tersebut.
4. Jika pose valid, area wajah dan tangan akan otomatis blur.

Cara memainkan bola:

1. Dekatkan jari atau telapak tangan ke bola.
2. Gerakkan tangan ke arah tertentu.
3. Bola akan terpukul mengikuti arah gerakan tangan.
4. Orang lain di samping juga bisa ikut memukul bola jika tangannya terdeteksi kamera.

## Catatan untuk MacBook

Jika kamera tidak terbuka, buka pengaturan berikut:

```text
System Settings > Privacy & Security > Camera
```

Lalu izinkan aplikasi yang digunakan untuk menjalankan program, misalnya:

* Terminal
* Python
* Visual Studio Code

Setelah itu, jalankan ulang program.

## Cara Kerja Singkat

Program membaca frame kamera secara realtime menggunakan OpenCV. Setiap frame diproses oleh MediaPipe untuk mendeteksi tangan dan wajah.

MediaPipe Hands digunakan untuk membaca titik-titik landmark tangan. Dari titik tersebut, program menentukan apakah jari telunjuk, tengah, manis, dan kelingking sedang terbuka atau tertutup.

Jika telunjuk dan tengah terbuka, sementara manis dan kelingking tertutup, maka program menganggap pose tersebut sebagai pose dua jari. Saat pose dua jari terdeteksi, area wajah dan tangan akan diberi efek blur.

MediaPipe Face Mesh digunakan untuk menampilkan titik wajah seperti mata, hidung, mulut, dan area wajah. Selain itu, bola interaktif dibuat dengan logika sederhana berbasis posisi tangan. Jika gerakan tangan cukup cepat dan dekat dengan bola, bola akan terdorong sesuai arah gerakan tangan.

## Tujuan Project

Project ini dibuat sebagai contoh penerapan computer vision secara realtime menggunakan kamera laptop. Fitur yang ditampilkan meliputi deteksi wajah, deteksi tangan, gesture recognition, blur otomatis, dan interaksi sederhana berbasis gerakan tangan.

## Lisensi

Project ini bebas digunakan untuk pembelajaran, eksperimen, dan pengembangan lebih lanjut.

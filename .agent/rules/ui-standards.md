---
trigger: glob
globs: "index.html, **/*.html, **/*.css"
description: Standar rekayasa antarmuka AI for UI (aiforui.dev) yang otomatis diterapkan saat mengedit index.html
---

# Standar Desain & Rekayasa Antarmuka — AI for UI (`aiforui.dev`)

Aturan ini **wajib diterapkan secara otomatis** setiap kali membuat, memperbarui, atau me-review `index.html` (dan aset tampilan terkait) pada proyek **AI Nutrition Track — YOLOv8**.

---

## 1. Konsistensi Skala Spasi & Tipografi
- **Ritme Spasi Ketat (4px / 8px Grid):** Gunakan skala spasi yang konsisten (`4px`, `8px`, `12px`, `16px`, `20px`, `24px`, `32px`). Hindari padding berlebih yang membuat kartu terlihat kosong seperti template generik.
- **Hierarki Tipografi Disiplin:** Pertahankan pasangan font editorial + UI proyek (`Instrument Serif` untuk judul/editorial aksen dan `Plus Jakarta Sans` untuk teks antarmuka), dengan ukuran, bobot, dan `line-height` yang jelas antara heading, label, dan body.
- **Metrik Numerik Sejajar:** Selalu gunakan `tabular-nums` (`font-variant-numeric: tabular-nums`) untuk angka kalori, makro nutrisi, skor confidence YOLO, timer, dan persentase agar angka tidak bergeser saat nilai berubah.

## 2. Hierarki Visual & Kedalaman Halus
- **Satu Fokus Utama per Bagian:** Setiap layar atau kartu harus memiliki hierarki primer, sekunder, dan tersier yang jelas tanpa kompetisi visual antar elemen.
- **Kedalaman Halus alih-alih Border Tebal:** Hindari border solid yang kaku/berat. Gunakan permukaan bertingkat, hairline border transparan halus, dan shadow berlapis lembut yang menyatu dengan palet hangat (`#E8E2D9` / `#FFF9F1`).
- **Kelengkapan State Interaktif:** Setiap elemen interaktif (tombol, input, tab, preset, kartu klik) wajib memiliki state `hover`, `active`, `focus-visible`, dan `disabled` yang tegas serta konsisten.

## 3. Kontras Warna Aksesibel (WCAG AA)
- **Keterbacaan Terjamin:** Pertahankan rasio kontras minimal **4.5:1** untuk teks normal dan **3:1** untuk teks besar, ikon bermakna, serta batas kontrol form pada palet hangat (`#FFF9F1` surface dan `#292D29` primary ink).
- **Hindari Teks Muted Terlalu Pudar:** Jangan gunakan opasitas rendah yang membuat label nutrisi, status deteksi, atau teks placeholder sulit dibaca di layar mobile.

## 4. Micro-Interaction & Motion Berkualitas
- **Kurva Easing yang Tepat:** Gunakan `ease-out` (deselerasi cepat ke posisi akhir) untuk elemen yang masuk/terbuka, dan `ease-in` untuk elemen yang keluar/tertutup.
- **Durasi Responsif:** Jaga transisi dan micro-interaction tetap singkat (**150ms–250ms**) agar UI terasa instan dan lincah.
- **Properti Ramah Performa:** Hanya animasikan `transform` dan `opacity` (atau properti composited). Dilarang menganimasikan properti pemicu layout reflow seperti `width`, `height`, `top`, `left`, atau `margin`.
- **Aksesibilitas Gerak:** Hormati `@media (prefers-reduced-motion: reduce)` untuk menonaktifkan atau meminimalkan animasi non-esensial.

## 5. Tata Letak Responsif Tanpa Elemen Bertumpuk
- **Keandalan Mobile-First Shell:** Pertahankan shell mobile (`max-w-[430px]`) bebas overflow horizontal (`overflow-x-hidden` bukan sebagai penutup bug layout, melainkan memastikan semua child benar-benar muat). Gunakan `100dvh` / `min-h-dvh` alih-alih `100vh` yang bermasalah di browser mobile, dan hormati `env(safe-area-inset-*)` untuk area bawah/navigation bar.
- **Target Sentuh Nyaman:** Pastikan tombol dan kontrol sentuh utama memiliki area klik minimal **44×44px** dan jarak antar kontrol memadai agar tidak bertumpuk atau salah tekan.
- **Zero Cumulative Layout Shift (CLS):** Tetapkan dimensi atau rasio aspek eksplisit untuk preview gambar makanan, hasil bounding box, dan skeleton loading agar konten tidak melompat saat dimuat.
- **Uji Kasus Ekstrem (Worst-Case Stress Check):** Desain komponen harus tetap rapi saat menerima nama makanan sangat panjang, nilai `0`, angka besar (ribuan kkal), atau hasil deteksi kosong/gagal.

## 6. Larangan Komponen UI Generik (Anti-AI-Slop)
- **Dilarang Pola Visual Klise:** Jangan gunakan gradien ungu/biru generik ala SaaS template, glow neon berlebihan, kartu bertumpuk seragam tanpa karakter, atau dekorasi emoji/badge yang tidak memiliki fungsi informasi nyata.
- **Dilarang Data Palsu:** Jangan menyisipkan statistik dummy atau metrik klaim kosong. Tampilkan data nutrisi, status kamera/upload, dan hasil inferensi YOLOv8 secara jujur, ringkas, dan autentik sesuai domain pelacakan nutrisi.

# Klasifikasi Cupang

Web untuk memprediksi jenis kelamin ikan cupang dari foto tampak samping. Model final memakai GrabCut, HOG, dan SVM linear. Panel hasil menampilkan skor per area dan menyediakan unduhan laporan serta mask segmentasi dalam format PNG.

## Deploy ke Vercel

Impor repo ini sebagai proyek Vercel. Gunakan root direktori repo. Pengaturan halaman statis dan fungsi Python sudah ada di `vercel.json`.

Setelah deployment selesai, klik **Jalankan contoh** untuk menguji prediksi. Foto unggahan sendiri dibatasi hingga 4 MB dan diproses di memori.

Foto demo oleh [Daniella Vereeken](https://commons.wikimedia.org/wiki/File:CTPK_Multi_M_-_Betta-Online.jpg), berlisensi [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).

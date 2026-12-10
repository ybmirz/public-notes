---
title: Vacuum Evaporation
description: Physical Vapor Depotition (PVD) adalah metode pelapisan dengan cara menguapkan bahan pelapis secara fisik dan mengembunkan pada subtrat atau material yang akan dilapisi pada suhu tertentu dalam kondisi vakum.^1^ Terdapat berbagai jenis metode PVD antara lain sputtering, laser ablation dan vacuum eva
authors:
- name: Samuel Hia
  nim: '20226013'
course: FI5131 Material Elektronik
lecturer: Prof. Dr. Eng. Mikrajuddin Abdullah, M.Si.
year: 2026
lang: id
chapter: pvd
section: Evaporasi Vakum
order: 1
tags:
- fi5131-classwork
- author/20226013
- evaporasi-vakum
source_file: original/Vacuum Evaporation_Samuel Hia 20226013.docx
source_sha256: e328f5246897c8a094d49475e20fa5c739773758c931a88084368206018f5212
conversion: docx-pandoc
aliases: []
draft: false
body_sha256: "4f71bd9f65862d1f13345ffdb371db7be60ec441661f733ee00cba0039f3e632"
publish: true
---
**Physical Vapor Depotition (PVD)**

**Vacuum Evaporation**

(Samuel Hia, 20226013)

1.  **Pengertian**

***Physical Vapor Depotition* (PVD)** adalah metode pelapisan dengan cara menguapkan bahan pelapis secara fisik dan mengembunkan pada subtrat atau material yang akan dilapisi pada suhu tertentu dalam kondisi vakum.^1^ Terdapat berbagai jenis metode PVD antara lain *sputtering,* *laser ablation* dan *vacuum evaporation.* Tulisan ini secara khusus membahas *vacuum evaporation* dan dibatasi pada *thermal evaporation* dan *electron-beam evaporation* (e*-beam*).

***Vacuum evaporation*** (*vacuum deposition*) adalah metode deposisi lapisan tipis secara fisik tanpa reaksi kimia yang dilakukan dengan memanaskan material sumber hingga suhu tinggi di dalam ruang vakum tinggi ($P < 10^{- 5}\ Torr$, di mana $1\ atm = 760\ Torr$) menggunakan pemanas resistif/termal maupun berkas elektron (*e-beam*). Kondisi vakum tinggi diperlukan untuk meminimalkan tumbukan atom uap dengan partikel gas latar belakang sehingga atom dapat bergerak lurus (*line-of-sight deposition*) menuju substrat (*wafer*) dan menempel secara fisik dengan laju deposisi tertentu.^2^

***Thermal evaporation*** (atau disebut juga evaporasi resistif) adalah teknik deposisi uap fisik dimana material sumber dipanaskan hingga menguap atau menyublim dengan cara mengalirkan arus listrik tinggi melalui elemen pemanas bertahanan tinggi (seperti filamen atau *boat* berbahan logam refraktori tungsten, tantalum, atau molibdenum) di dalam ruang vakum tinggi^2^. Untuk lebih memahami perhatikan gambar 1 di bawah.

![Figure 19. Refer to the image caption for details.](vacuum-evaporation-fig-01.png)

Gambar 1a. Diagram skematik susunan alat evaporasi termal

***E-beam evaporation*** adalah teknik PVD yang memanfaatkan berkas elektron terfokus berenergi tinggi (diakselerasi dengan tegangan DC sekitar 10 kV dan dibelokkan oleh medan magnet) untuk memanaskan serta menguapkan material sumber di dalam ruang vakum tinggi^2^. Metode ini sanggup melelehkan material refraktori ber-titik lebur sangat tinggi (seperti tungsten, grafit, platinum, hingga oksida dielektrik) dengan laju deposisi tinggi serta kontrol ketebalan yang sangat presisi^3^. Untuk lebih memahami pertahikan gambar 2 berikut

![Figure 24. Refer to the image caption for details.](vacuum-evaporation-fig-02.png)

Gambar 1b. Diagram skematik susunan alat evaporasi *e-beam*

Perbandingan antara evaporasi termal dan evaporasi *e-beam* bisa dilihat pada tabel berikut

  ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  **Parameter Deposisi**                           **Evaporasi Termal (Thermal Evaporation)**                                                   **Evaporasi Berkas Elektron (E-Beam)**
  ------------------------------------------------ -------------------------------------------------------------------------------------------- --------------------------------------------------------------------------------------------------------------
  **Jenis Material (Material)**                    Logam atau material dengan titik lebur rendah (Metal or low melt-point materials)            Logam maupun material dielektrik\
                                                                                                                                                (Both metal and dielectrics)

  **Evaporan Tipikal (Typical Evaporant)**         Au, Ag, Al, Cr, Sn, Sb, Ge, In, Mg, Ga, CdS, PbS, CdSe, NaCl, KCl, AgCl, MgF₂, CaF₂, PbCl₂   Semua bahan pada Thermal, ditambah: Ni, Pt, Ir, Rh, Ti, V, Zr, W, Ta, Mo, Al₂O₃, SiO, SiO₂, SnO₂, TiO₂, ZrO₂

  **Tingkat Impuritas / Kontaminasi (Impurity)**   Tinggi                                                                                       Rendah

  **Laju Deposisi (Deposition Rate)**              $$1\sim 20\ \mathring{\mathrm{A}}\ /s$$                                                      $$10\sim 100\ \mathring{\mathrm{A}}/s$$

  **Rentang Suhu Operasi (Temperature Range)**     $$\sim\ 1800\ {^\circ}$$                                                                     $$\sim\ 3000\ {^\circ}C$$

  **Estimasi Biaya Alat (Cost)**                   Rendah                                                                                       Tinggi
  ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

2.  **Mekanisme *Vacuum Evaporation***

> Mekanisme *vacuum evaporation* berlangsung dalam tiga tahap berurutan. Pertama, material sumber dipanaskan di dalam ruang vakum hingga atom atau molekulnya memperoleh energi yang cukup untuk meninggalkan permukaan, baik melalui penguapan (fase cair ke uap) maupun sublimasi (fase padat ke uap). Kedua, atom atau molekul uap bergerak melintasi ruang vakum menuju substrat. Karena tekanan ruang sangat rendah, jarak bebas rata-rata atom uap lebih besar daripada jarak antara sumber dan substrat, sehingga atom bergerak lurus tanpa banyak tumbukan dengan gas sisa. Ketiga, atom uap yang tiba di permukaan substrat yang lebih dingin mengembun, menempel, lalu membentuk lapisan tipis melalui proses nukleasi dan pertumbuhan. Sebagai ilustrasi perhatikan gambar 2 berikut.

![](vacuum-evaporation-fig-03.png)

Gambar 2a. Diagram Skematik Susunan Alat Vacuum Deposition

> Dari ketiga tahap tersebut, laju pembentukan lapisan pada dasarnya ditentukan oleh seberapa banyak atom yang meninggalkan sumber per satuan waktu dan seberapa banyak di antaranya yang sampai ke substrat. Jumlah atom yang menguap sangat bergantung pada suhu sumber melalui tekanan uap, sedangkan jumlah yang tiba di substrat bergantung pada geometri sistem, yaitu jarak dan sudut antara sumber dan substrat. Oleh karena itu, bagian ini menguraikan secara kuantitatif hubungan antara tekanan uap, fluks molekul, laju penguapan, dan laju deposisi film.

Setiap material mempunyai kecenderungan untuk berpindah dari fase terkondensasi menuju fase uap. Kecenderungan ini direpresentasikan oleh *vapor pressure*.^1^ Laju penguapan bergantung pada tekanan uap sumber dan tekanan ruang. Logam menguap dengan laju memadai apabila tekanan uap melampaui 1 Nm^-2^ dan tekanan ruang lebih rendah dari 10^-3^ Nm^-2^. Tekanan uap diberikan oleh persamaan:

  ------------------------------------------------------------------------------------------------------------
  $$P_{e} = 3 \times 10^{12}\sigma^{3/2}T^{- 1/2}e^{\left( - \frac{\mathrm{\Delta}H}{NkT} \right)}$$   \(1\)
  ---------------------------------------------------------------------------------------------------- -------

  ------------------------------------------------------------------------------------------------------------

Dimana $\sigma$ merupkana tegangan permukaan cairan,$\ k$ adalah konstanta Boltzman, $T$ \[K\] adalah suhu sumber, $N$ adalah bilangan avogadro dan $\mathrm{\Delta}H$ adalah entalpi penguapan.

Setelah tekanan uap diketahui, jumlah atom yang meninggalkan sumber per satuan luas per detik dihitung dengan fluks molekul (J). Fluks ini sebanding dengan tekanan uap (P) dan berkurang jika massa atom (m) atau suhu (T) lebih besar.

  -----------------------------------------------------------------------
  $$J = \sqrt{\frac{P_{e}^{2}}{2\pi kTm}}$$                       \(2\)
  --------------------------------------------------------------- -------

  -----------------------------------------------------------------------

di mana $m$ adalah massa atom atau molekul.

Fluks J menyatakan jumlah atom yang meninggalkan sumber per detik untuk setiap satuan luas permukaan. Namun, material yang menguap berasal dari seluruh permukaan sumber, sehingga J perlu dikalikan dengan luas permukaan sumber ($A_{s}$) dan massa per atom (m). Hasilnya adalah laju penguapan ($R_{e}$), yaitu total massa material yang meninggalkan sumber setiap detik. Besaran inilah yang nantinya menjadi masukan untuk menghitung seberapa cepat film terbentuk di substrat.

  -----------------------------------------------------------------------
  $$R_{e} = JmA_{s} = P_{e}A_{s}\sqrt{\frac{m}{2\pi kT}}$$        \(3\)
  --------------------------------------------------------------- -------

  -----------------------------------------------------------------------

Setelah laju penguapan ($R_{e}$) diketahui, langkah berikutnya adalah menentukan seberapa cepat film terbentuk pada substrat, yang bergantung pada geometri antara sumber dan substrat. Gambar 2b. menunjukkan dua model sumber pada substrat datar: (a) sumber titik, yang memancarkan atom sama ke segala arah, dan (b) sumber permukaan datar kecil.

![](vacuum-evaporation-fig-04.png)

Gambar 2b. Geometri fluks dan deposisi pada area kecil dudukan wafer datar untuk: (a) sumber titik dan (b) sumber permukaan datar berukuran kecil

Pada kedua model, $h$ adalah jarak vertikal sumber ke substrat, $\mathcal{l\ }$adalah jarak mendatar dari titik di atas sumber, $r$ adalah jarak lurus sumber ke luasan substrat $A_{k}$, serta $\theta_{i}$ dan $\theta_{k}$ masing-masing adalah sudut emisi dari sumber dan sudut datang pada substrat. Dengan geometri ini, laju deposisi $v$ dapat dihitung untuk masing-masing model, dimulai dari sumber titik yang lebih sederhana, kemudian sumber permukaan kecil yang lebih mendekati kondisi sebenarnya pada evaporasi^4^.

  ----------------------------------------------------------------------------
        $$v = \frac{R_{e}}{\Omega\ \rho\ r^{2}}\cos\theta_{k}$$         \(4\)
  -------------------------------------------------------------------- -------
   $$v = \frac{R_{e}}{\pi\ \rho\ r^{2}}\cos\theta_{i}\cos\theta_{k}$$   \(5\)

  ----------------------------------------------------------------------------

Pada kedua persamaan, v adalah laju deposisi atau laju penebalan film pada substrat (m/s) dan $\rho$ adalah massa jenis film yang terdeposisi, yaitu massa jenis material sumber (kg/m³). Khusus pada sumber titik, Ω adalah sudut ruang emisi (steradian), yaitu 4π jika atom dipancarkan ke segala arah dan 2π jika hanya ke atas.

3.  **Contoh Hasil *Vacuum Evaporation* dan Sifat-sifat yang dihasilkan**

<!-- -->

a.  Deposisi $MgF_{2}$ pada gelas *Borofloat*

![](vacuum-evaporation-fig-05.png)

Gambar 3. Ilustrasi lapisan tipis MgF₂ hasil *vacuum evaporation* (merah) pada substrat kaca, dibandingkan dengan lapisan MgF₂ hasil sol-gel (biru).

Deposisi Magnesium Fluorida $MgF_{2}$ pada kaca *Borofloat* menggunakan teknik Electron Beam Evaporation (*e-beam* *evaporation*) berfungsi membentuk lapisan dielektrik film tipis berkemurnian tinggi yang memiliki indeks bias sangat rendah ($n = 1,38$) serta transmisi optik tinggi di $92 - 94\ \%$ pada spektrum tampak (VIS) dan inframerah dekat (NIR) sebagai lapisan anti-refleksi. Dari sisi elektronik, lapisan $MgF_{2}$ hasil (*e-beam* *evaporation)* memberikan isolasi listrik yang sangat kuat tanpa kebocoran arus (*zero leakage current*) di atas jalur konduktif. Pengaturan pemanasan substrat ($300\ {^\circ}C - 400{^\circ}C$) selama proses (*e-beam* *evaporation*) mengubah mikrostruktur film dari kolom berpori menjadi struktur kristal yang lebih padat dan ultra-halus, sehingga mampu mencegah penetrasi kelembapan dan menjaga kestabilan sifat fotonik serta dielektrik lapisan dalam jangka panjang.

b.  Deposisi Multilayer Logam (Cu dan Ti/Al) pada Plastik

![](vacuum-evaporation-fig-06.jpeg)

Gambar 4. Ilustrasi Deposisi Multilayer Logam (Cu dan Ti/Al) pada Plastik

Deposisi lapisan tipis logam melalui proses *vacuum metallization* (PVD) bertujuan untuk memberikan sifat fungsional logam pada permukaan material plastik yang semula bersifat isolator. Melalui pengendapan uap logam secara atom demi atom \[dimulai dari lapisan tembaga ($Cu$) yang tertanam kuat ke permukaan plastik untuk menciptakan konduktivitas listrik dan kemampuan perisai interferensi elektromagnetik (*EMI shielding*), lalu diikuti lapisan tipis pelindung seperti titanium ($Ti$), nikel-kromium ($NiCr$), atau aluminium ($Al$)\] permukaan plastik memperoleh ketahanan dan kekerasan yang lebih tinggi. Proses pada suhu rendah ini menghasilkan lapisan ultra-tipis yang melekat erat tanpa merusak substrat polimer maupun mengubah toleransi dimensi komponen.

4.  **Aplikasi PVD Evaporasi**

<!-- -->

a.  OLED

![](vacuum-evaporation-fig-07.jpeg)

Gambar 5. Ilustrasi layar OLED

OLED (*Organic Light-Emitting Diode*) adalah komponen optoelektronik berlapis tipis berbasis material organik yang memancarkan cahaya saat dialiri arus listrik. Teknologi ini berfungsi sebagai panel layar hemat daya dengan kontras tinggi pada perangkat seperti *smartphone* dan televisi. Pembuatannya mengandalkan *Vacuum Thermal Evaporation*, yaitu proses penguapan material organik dan elektroda logam di dalam ruang vakum tinggi agar mengembun secara berlapis ke atas substrat. Lingkungan vakum tersebut mencegah kontaminasi udara dan memastikan ketebalan lapisan akurat dalam skala nanometer demi menjaga efisiensi cahaya.

b.  Sel Surya Lapis Tipis CIGS

![](vacuum-evaporation-fig-08.jpeg)

Gambar 6. Ilustrasi Sel surya lapisan tipis CIGS

Sel surya lapisan tipis CIGS tersusun atas tumpukan film tipis di atas substrat kaca—mulai dari kontak belakang Molibdenum ($Mo$), lapisan penyerap aktif CIGS, lapisan penyangga CdS, hingga jendela konduktif transparan i-ZnO/ZnO —yang difabrikasi melalui proses PVD vakum seperti *co-evaporation*. Dengan mengontrol parameter deposisi vakum untuk rekayasa komposisi penyerap, optimasi antarmuka, dan penambahan dopan alkali, efisiensi sel CIGS sambungan tunggal dapat melampaui $23,6\%$, bahkan menembus $29\%$ ketika diintegrasikan dalam struktur tandem *Perovskite/CIGS*.

5.  **Referensi**

<!-- -->

1.  Purwanto, H. (2006). Perlakuan permukaan dengan deposisi uap fisis. *Jurnal Teknik Mesin Universitas Wahid Hasyim Semarang*, 16–19.

2.  Cui, B. (n.d.). *Thin film deposition - II: Physical vapor deposition (PVD): Evaporation and sputtering* \[Slide kuliah\]. Department of Electrical and Computer Engineering, University of Waterloo. <https://staff-old.najah.edu/sites/default/files/3%20Thin%20film%20deposition%20_%20II.pdf>

3.  Doolittle, A. (n.d.). *Lecture 12: Physical vapor deposition: Evaporation and sputtering (Metallization)* \[Slide kuliah\]. School of Electrical and Computer Engineering, Georgia Institute of Technology. <https://alan.ece.gatech.edu/ECE6450/Lectures/ECE6450L12-Physical%20Deposition.pdf>

4.  Shivasharma, T. K., Upadhyay, N., Deshmukh, T. B., & Sankapal, B. R. (2023). *Exploring vacuum-assisted thin films toward supercapacitor applications: Present status and future prospects*. *ACS Omega*, 8(41), 37685–37719. <https://doi.org/10.1021/acsomega.3c05285>

5.  Plummer, J. D., Deal, M. D., & Griffin, P. B. (1999). *Silicon VLSI technology: Fundamentals, practice and modeling*. Prentice Hall.

6.  Schmidl, L., Schmidl, G., Gawlik, A., Dellith, J., Hübner, U., Tympel, V., Schmidl, F., Plentz, J., Geis, C., & Haselmann, H. (2019). *Combining super-resolution microscopy with neuronal network recording using magnesium fluoride thin films as cover layer for multi-electrode array technology*. *Scientific Reports*.

7.  Sumber gambar

<!-- -->

i.  gambar 1a dan 1b: Shivasharma et al. (2023)

ii. gambar 2a dan 2b: Plummer et al. (1999)

iii. gambar 3 : <https://link.springer.com/article/10.1007/s10971-022-05977-9>

iv. gambar 4: <https://tennmaxglobal.com/products/vacuum-metallization/>

v.  gambar 5 : <https://www.mdpi.com/1420-3049/30/6/1305>

vi. gambar 6: <https://www.sciepublish.com/article/pii/979>

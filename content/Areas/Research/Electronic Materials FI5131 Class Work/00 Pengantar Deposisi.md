---
title: "Pengantar: Apa itu Deposisi Lapisan Tipis?"
description: "Pengantar buku kelas FI5131: apa itu lapisan tipis dan deposisi, tahapan umum penumbuhan lapisan, beda PVD, CVD, dan deposisi elektrokimia, dan peta metode di buku ini."
tags:
  - fi5131-classwork
publish: true
---

Halaman ini adalah pengantar untuk seluruh buku. Bacalah lebih dulu, lalu lanjutkan ke [[Areas/Research/Electronic Materials FI5131 Class Work/01 Deposisi Fisis (PVD)/index|Bab 1 · Deposisi Fisis (PVD)]] dan [[Areas/Research/Electronic Materials FI5131 Class Work/02 Deposisi Kimia (CVD)/index|Bab 2 · Deposisi Kimia (CVD)]], lalu [[Areas/Research/Electronic Materials FI5131 Class Work/03 Deposisi Elektrokimia (ECD)/index|Bab 3 · Deposisi Elektrokimia (ECD)]].

## Lapisan tipis

**Lapisan tipis** (*thin film*) adalah lapisan material dengan tebal dari beberapa lapis atom (sekitar nanometer) sampai beberapa mikrometer, yang ditumbuhkan di atas permukaan bahan lain. Bahan dasar itu disebut **substrat**, misalnya wafer silikon, kaca, safir, logam, atau plastik.

Pada skala setipis itu, sifat material ditentukan bukan hanya oleh jenis bahannya, tetapi juga oleh cara lapisan itu tumbuh: ukuran butir kristal, cacat, tegangan, kekasaran, dan kemurniannya. Karena itu, cara menumbuhkan lapisan sama pentingnya dengan bahan yang dipilih.

Hampir semua perangkat elektronik modern adalah tumpukan lapisan tipis: oksida gerbang dan kontak logam pada transistor, lapisan aktif pada LED dan laser semikonduktor, lapisan penyerap pada sel surya, sampai lapisan pelindung dan antirefleksi.

## Deposisi

**Deposisi** adalah proses menumbuhkan lapisan tipis di atas substrat. Pada semua metode di buku ini, prosesnya bisa dibagi menjadi tiga tahap:

1. **Sumber**: material lapisan disiapkan dalam bentuk yang bisa berpindah, yaitu uap atom atau molekul (diuapkan, ditembak ion, atau diablasi laser) atau gas prekursor yang membawa unsur-unsurnya.
2. **Transport**: atom, molekul, atau gas itu bergerak dari sumber ke substrat, di ruang vakum atau dalam aliran gas.
3. **Penumbuhan di permukaan**: partikel yang tiba menempel (adsorpsi), bergerak di permukaan (difusi), berkumpul membentuk inti (nukleasi), lalu tumbuh menjadi lapisan utuh. Pada metode kimia, di tahap ini juga terjadi reaksi, dan produk sampingnya dibuang.

Beberapa besaran muncul berulang kali di hampir semua artikel:

- **Tekanan dan vakum.** Makin rendah tekanan, makin jauh sebuah atom bisa terbang tanpa menumbuk molekul gas lain. Jarak rata-rata ini disebut *jalan bebas rata-rata* (*mean free path*), $\lambda = \dfrac{k_B T}{\sqrt{2}\,\pi d^2 p}$. Untuk udara pada suhu kamar, $\lambda$ sekitar 5 cm pada $10^{-3}$ Torr dan sekitar puluhan meter pada $10^{-6}$ Torr. Itulah sebabnya PVD dan MBE membutuhkan vakum tinggi: atom harus sampai ke substrat tanpa bertumbukan dan tanpa tercemar.
- **Suhu substrat.** Suhu mengatur seberapa jauh atom bisa berdifusi di permukaan sebelum "terkunci", sehingga menentukan apakah lapisannya amorf, polikristal, atau kristal tunggal (epitaksi). Pada CVD, suhu juga menentukan laju reaksi kimianya.
- **Laju deposisi.** Laju yang lambat memberi waktu atom menata diri (penting untuk epitaksi), sedangkan laju yang cepat penting untuk produksi.

## Dua keluarga: PVD dan CVD

Metode deposisi dibagi menjadi dua keluarga besar menurut **bagaimana material lapisan sampai ke substrat**:

| | Deposisi Fisis (PVD) | Deposisi Kimia (CVD) |
|---|---|---|
| Asal material lapisan | Sumber padat yang diuapkan, ditembak ion, atau diablasi laser | Gas prekursor yang bereaksi kimia |
| Yang terjadi di substrat | Atom atau uap mengembun dan menempel | Reaksi kimia membentuk padatan; produk samping dibuang |
| Lingkungan | Umumnya vakum tinggi; atom bergerak lurus (*line-of-sight*) | Aliran gas; substrat dipanaskan atau dibantu plasma |
| Kelebihan khas | Murni; cocok untuk logam dan paduan | Lapisan merata (konformal), bahkan pada permukaan berlekuk |
| Keterbatasan khas | Sulit melapisi parit dan dinding samping secara merata | Butuh prekursor yang tepat; produk samping bisa beracun atau korosif |

Di luar dua keluarga itu ada **deposisi dari larutan**. Contohnya di buku ini adalah **deposisi elektrokimia** (elektrodeposisi): ion logam dalam elektrolit cair direduksi oleh arus listrik di permukaan substrat yang dijadikan katoda. Tidak perlu vakum dan bisa berjalan pada suhu ruang, tetapi substratnya harus konduktif.

## Peta metode di buku ini

**[[Areas/Research/Electronic Materials FI5131 Class Work/01 Deposisi Fisis (PVD)/index|Bab 1 · Deposisi Fisis (PVD)]]**, dibedakan menurut cara memberi energi pada sumber:

- [[Areas/Research/Electronic Materials FI5131 Class Work/01 Deposisi Fisis (PVD)/01 Sputtering/index|Sputtering]]: atom target dilepas oleh tumbukan ion dari plasma.
- [[Areas/Research/Electronic Materials FI5131 Class Work/01 Deposisi Fisis (PVD)/02 Laser Ablation/index|Laser Ablation]]: pulsa laser singkat melepas material dari target.
- [[Areas/Research/Electronic Materials FI5131 Class Work/01 Deposisi Fisis (PVD)/03 Evaporasi Vakum/index|Evaporasi Vakum]]: sumber dipanaskan sampai menguap, secara resistif atau dengan berkas elektron.
- [[Areas/Research/Electronic Materials FI5131 Class Work/01 Deposisi Fisis (PVD)/04 MBE/index|MBE]]: berkas atom di vakum ultra-tinggi menumbuhkan kristal lapis demi lapis.

**[[Areas/Research/Electronic Materials FI5131 Class Work/02 Deposisi Kimia (CVD)/index|Bab 2 · Deposisi Kimia (CVD)]]**, dibedakan menurut sumber energi reaksi dan jenis prekursornya:

- [[Areas/Research/Electronic Materials FI5131 Class Work/02 Deposisi Kimia (CVD)/01 Prinsip Dasar CVD/index|Prinsip Dasar CVD]]: mekanisme umum yang dipakai semua varian CVD.
- [[Areas/Research/Electronic Materials FI5131 Class Work/02 Deposisi Kimia (CVD)/02 PECVD/index|PECVD]]: plasma membantu reaksi sehingga suhu substrat bisa lebih rendah.
- [[Areas/Research/Electronic Materials FI5131 Class Work/02 Deposisi Kimia (CVD)/03 MOCVD/index|MOCVD]]: prekursor organologam untuk semikonduktor III–V.
- [[Areas/Research/Electronic Materials FI5131 Class Work/02 Deposisi Kimia (CVD)/04 ALD/index|ALD]]: prekursor bergantian dengan reaksi yang berhenti sendiri, untuk kontrol tebal per lapis atom.

**[[Areas/Research/Electronic Materials FI5131 Class Work/03 Deposisi Elektrokimia (ECD)/index|Bab 3 · Deposisi Elektrokimia (ECD)]]**, deposisi dari larutan dengan bantuan arus listrik:

- [[Areas/Research/Electronic Materials FI5131 Class Work/03 Deposisi Elektrokimia (ECD)/01 Elektrodeposisi/index|Elektrodeposisi]]: ion logam dalam elektrolit direduksi di katoda dan tumbuh menjadi lapisan.

## Istilah yang sering muncul

- **Substrat**: bahan dasar tempat lapisan ditumbuhkan.
- **Target / sumber**: material padat yang diuapkan atau ditembak pada PVD.
- **Prekursor**: senyawa gas atau uap yang membawa unsur lapisan pada CVD.
- **Epitaksi**: penumbuhan lapisan kristal yang orientasinya mengikuti kristal substrat.
- **Konformal**: tebal lapisan sama di semua bagian permukaan, termasuk dinding dan parit.
- ***Line-of-sight***: atom bergerak lurus dari sumber ke substrat, sehingga bagian yang "terhalang" sulit terlapisi.
- **Plasma**: gas yang sebagian terionisasi; dipakai pada sputtering dan PECVD sebagai sumber ion dan spesies reaktif.
- **Elektrolit**: larutan (atau lelehan) berisi ion yang menghantarkan arus; pada elektrodeposisi, sumber material lapisan.
- **Katoda / anoda**: elektroda tempat terjadi reduksi / oksidasi; pada elektrodeposisi, substrat adalah katodanya.

Daftar penulis setiap artikel ada di [[Kontributor]].

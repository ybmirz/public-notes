---
title: MOCVD (Metal-organic chemical vapor deposition)
description: Metal-organic chemical vapor deposition (MOCVD) merupakan teknik penumbuhan kristal yang digunakan untuk menghasilkan lapisan tipis (thin films) dengan kemurnian tinggi, khususnya pada material semikonduktor majemuk golongan III–V (Noor et al., 2026).
authors:
- name: Muhammad Ilham Gusti Yuliantoro
  nim: '20226002'
course: FI5131 Material Elektronik
lecturer: Prof. Dr. Eng. Mikrajuddin Abdullah, M.Si.
year: 2026
lang: id
chapter: cvd
section: MOCVD
order: 1
tags:
- fi5131-classwork
- author/20226002
- mocvd
source_file: original/20226002_Muhammad_Ilham_Gusti_Yuliantoro_Tugas_Besar.docx
source_sha256: 222a061e6882039290b339dce06d7e041f8e60bc29be7418db9fd4b8c18afe4e
conversion: docx-pandoc
aliases: []
draft: false
body_sha256: "6b55b732a13cd2ef4747c6f563c011f02a09c3dd72e02760c3e0f7d7b496eff9"
publish: true
---
**MOCVD (Metal-organic chemical vapor deposition)**

A.  **Definisi**

Metal-organic chemical vapor deposition (MOCVD) merupakan teknik penumbuhan kristal yang digunakan untuk menghasilkan lapisan tipis (thin films) dengan kemurnian tinggi, khususnya pada material semikonduktor majemuk golongan III–V (Noor et al., 2026). Seiring perkembangan rekayasa material untuk melampaui batasan hukum Moore, MOCVD telah menjadi teknik manufaktur skala besar yang mapan untuk fabrikasi perangkat elektronik dan fotonik generasi berikutnya (Bohr & Young, 2017; Lundstrom & Alam, 2022). Beberapa keunggulan utama dari MOCVD adalah kendali yang sangat presisi terhadap konsentrasi doping, komposisi kimia, suhu, dan parameter pertumbuhan sehingga memudahkan fabrikasi struktur perangkat yang kompleks— meliputi sel surya multi-junction III–V, perangkat elektronika daya berbasis GaN, micro-light emitting diodes (micro-LEDs), serta nano-LEDs (Bohlemann et al., 2024; Davies et al., 2023; Saxena et al., 2025).

Selain itu, skalabilitas, keseragaman lapisan pada wafer berdiameter besar, dan efisiensi produksi MOCVD memfasilitasi transisinya dari demonstrasi skala laboratorium menuju produksi industri massal (Maury, 1995; Juergensen, 2001). Dalam literatur dan praktik industri, teknik ini juga dikenal dengan beberapa istilah padanan, yaitu Metal-Organic Vapor Phase Epitaxy (MOVPE), Metal-Organic Vapor Deposition (MOVD), serta Organometallic Vapor Phase Epitaxy (OMVPE) (Thompson, 1997; Stringfellow, 1999). Keterbaruan teknologi MOCVD saat ini turut mencakup aplikasi integrasi fotonik heterogen pada platform silikon dan pengembangan teknologi kuantum optik (Fujii et al., 2021; Zhou et al., 2023). Secara fundamental, MOCVD memberikan kendali tinggi terhadap komposisi paduan, ketebalan lapisan hingga tingkat satu lapisan atom (monolayer), profil doping, dan ketajaman antarmuka (interface) pada semikonduktor golongan III–V (Noor et al., 2026).

Jika dibandingkan dengan metode deposisi lapisan tipis lainnya—seperti Molecular Beam Epitaxy (MBE), Chemical Bath Deposition (CBD), Atomic Layer Deposition (ALD), sputtering, dan thermal evaporation—MOCVD menempati posisi unggul untuk produksi semikonduktor majemuk skala industri (Seshan, 2012). Metode MBE memang menawarkan presisi skala atomik, tetapi laju pertumbuhannya lambat, membutuhkan vakum ultra-tinggi (UHV) yang mahal, dan sulit menangani unsur bertekanan uap tinggi seperti fosfor (Hidayat & Usman, 2024). Sebaliknya, CBD berbiaya murah namun menghasilkan lapisan polikristalin/amorf dengan kepadatan cacat tinggi (Sengupta et al., 2023), sedangkan ALD unggul untuk lapisan dielektrik ultra-tipis tetapi memiliki throughput yang rendah untuk lapisan epitaksial tebal (Gupta et al., 2022).

B.  **Mekanisme**

Penumbuhan lapisan MOCVD terjadi ketika substrat (wafer) yang dipanaskan dipaparkan pada prekursor berbentuk gas sehingga memungkinkan deposisi lapisan semikonduktor kristal tunggal berkualitas tinggi secara epitaksial (Ludowise, 1985; Wright et al., 2002). Di dalam ruang reaksi (*reaction chamber*) MOCVD, gas prekursor untuk unsur golongan III—seperti indium, galium, dan aluminium—dialirkan bersama gas hidrida golongan V—seperti fosfina (PH₃), arsina (AsH₃), atau amonia (NH₃)—untuk membentuk lapisan semikonduktor majemuk III–V. Sebagai contoh, dalam deposisi paduan terner InₓGa₁₋ₓP, sistem menggunakan *trimethylgallium* (TMGa), *trimethylindium* (TMIn), dan fosfina (PH₃) sebagai prekursor utama, yang kemudian mengalami proses penguraian termal (*pirolisis*) dan terdeposisi pada permukaan substrat untuk menghasilkan lapisan tipis. Produk samping berupa gas metana (CH₄) dan hidrogen (H₂) dikeluarkan secara kontinu dari ruang reaksi menggunakan pompa vakum, sementara tekanan vakum rendah berkisar antara 10 torr hingga 100 torr dipertahankan di dalam ruang reaksi (Ludowise, 1985; Wright et al., 2002).

![](mocvd-metal-organic-chemical-vapor-deposition-fig-01.jpeg)

**Gambar 1.** Ruang reaksi MOCVD \[31\].

Reaksi-reaksi tersebut ditunjukkan sebagai berikut:

$$In\left( CH_{3} \right)_{3} \rightarrow In + 3CH_{3}$$

$$Ga\left( CH_{3} \right)_{3} \rightarrow Ga + 3CH_{3}$$

$$2PH_{3} \rightarrow 2P + 3H_{2}$$

$$xIn + P + (1 - x)Ga \rightarrow In_{x}Ga_{(1 - x)}P$$

Secara perangkat keras, sistem reaktor MOCVD (sebagaimana diilustrasikan dalam arsitektur reaktor horisontal pada Khanna, 2014) tersusun atas beberapa bagian fungsional utama yang bekerja secara terpadu:

- **Sistem Penyimpanan dan Penguapan Prekursor (Bubblers):** Senyawa organologam golongan III seperti trimethylaluminum (TMA), trimethylgallium (TMGa), trimethylindium (TMIn), serta sumber doping tipe-p seperti diethylzinc (DEZn) umumnya berwujud cair atau padat pada suhu ruang. Gas pembawa berkemurnian ultra-tinggi—seperti hidrogen (H₂) atau nitrogen (N₂)—dialirkan melewati tabung bubbler yang suhunya dikendalikan secara presisi untuk mengangkut uap jenuh organologam menuju manifold pencampur.

- **Saluran Gas Hidrida dan Dopan:** Gas reaktan golongan V seperti arsina (AsH₃) dan fosfina (PH₃), bersama gas dopan tipe-n seperti silana (SiH₄), dialirkan melalui katup pengatur aliran massa (mass flow controllers) terpisah agar tidak bereaksi sebelum memasuki zona reaksi utama.

- **Tabung Reaktor Kuarsa dan Graphite Susceptor:** Campuran gas prekursor dialirkan ke dalam tabung reaktor berbahan kuarsa (quartz tube) atau baja tahan karat berpendingin air. Di dalam tabung terdapat dudukan substrat miring atau berputar yang disebut susceptor, umumnya terbuat dari grafit bermurnian tinggi yang dilapisi silikon karbida (SiC) untuk mencegah korosi kimia oleh gas reaktif pada suhu tinggi.

- **Kumparan Pemanas Induksi RF (RF Induction Heater Coils):** Pemanasan difokuskan secara lokal pada susceptor dan wafer menggunakan kumparan induksi frekuensi radio (RF) maupun pemanas resistif hingga suhu pertumbuhan optimal (umumnya 550–1150 °C bergantung pada jenis material), sementara dinding reaktor dijaga tetap dingin untuk mencegah deposisi parasitik.

- **Sistem Pengendali Tekanan dan Pembuangan (Exhaust & Scrubber):** Tekanan di dalam tabung reaktor dipantau menggunakan manometer kapasitansi presisi (Baratron) yang terhubung ke katup pengatur (throttle valve) dan pompa vakum, sedangkan gas buang beracun dialirkan ke unit pembersih (scrubber) untuk dinetralkan.

> Pada tingkat mikroskopis, rangkaian mekanisme fisika dan kimia di dalam ruang reaksi MOCVD berlangsung melalui delapan tahapan berurutan (Noor et al., 2026):

1.  **Suplai dan Transportasi Uap Prekursor:** Uap organologam dari bubbler dan gas hidrida dialirkan ke zona reaksi melalui aliran konveksi paksa oleh gas pembawa (H₂ atau N₂).

2.  **Reaksi Awal di Fase Gas:** Saat mendekati zona bersuhu tinggi, molekul prekursor mengalami pemanasan awal; parameter tekanan rendah (10–100 torr) dan kecepatan aliran gas diatur sedemikian rupa untuk menekan reaksi prematur di fase gas yang dapat memicu pembentukan serbuk (nukleasi homogen) sebelum mencapai substrat.

3.  **Difusi Menembus Lapisan Batas (Boundary Layer):** Tepat di atas permukaan wafer terbentuk lapisan gas stagnan berkecepatan aliran mendekati nol yang disebut boundary layer. Molekul reaktan melintasi lapisan batas ini menuju permukaan substrat melalui mekanisme difusi massa.

4.  **Adsorpsi pada Permukaan Substrat:** Setelah mencapai permukaan wafer, molekul prekursor maupun spesies intermediet menempel secara kimiawi (kemisorpsi) pada permukaan kristal yang panas.

5.  **Difusi Permukaan (Surface Diffusion):** Energi termal dari susceptor memungkinkan atom-atom yang teradsorpsi (adatom) bermigrasi menyusuri permukaan substrat menuju situs ikatan kristal yang berenergi paling rendah, seperti tepi anak tangga kisi kristal (lattice step edge).

6.  **Pirolisis Sempurna dan Penumbuhan Lapisan Epitaksial:** Ikatan logam–karbon terputus sepenuhnya oleh energi panas; atom golongan III dan golongan V berikatan secara kovalen mengikuti orientasi kristalografi wafer di bawahnya, membentuk lapisan tipis kristal tunggal secara lapis demi lapis (epitaksi).

7.  **Desorpsi Produk Samping Volatil:** Gugus organik yang terlepas (seperti radikal metil –CH₃) langsung bereaksi dengan atom hidrogen membentuk molekul gas yang stabil dan mudah menguap (seperti metana, CH₄), lalu terlepas dari permukaan kristal dan berdifusi kembali menembus boundary layer.

8.  **Pembuangan Gas Sisa dari Reaktor:** Produk samping berbentuk gas bersama sisa prekursor yang tidak bereaksi disapu oleh aliran gas pembawa dan disedot keluar melalui katup pembuangan agar tidak mengontaminasi lapisan yang sedang tumbuh.

<!-- -->

C.  **Contoh hasil**

Sejak pertama kali didemonstrasikan untuk penumbuhan senyawa semikonduktor pada akhir dekade 1960-an oleh Manasevit (Manasevit & Simpson, 1969; Manasevit, 1972), perkembangan teknologi MOCVD telah menghasilkan spektrum material semikonduktor, oksida fungsional, dan nanostruktur berdimensi rendah yang sangat beragam. Berdasarkan tinjauan mutakhir oleh Noor et al. (2026), contoh hasil material dan struktur yang berhasil ditumbuhkan melalui MOCVD dapat dikelompokkan ke dalam empat kategori utama:

> **1. Semikonduktor Majemuk Golongan III–V (Biner, Terner, dan Kuaterner)**

Kelompok material ini merupakan produk utama dan paling mapan dari teknologi MOCVD karena memiliki celah pita energi langsung (direct bandgap) dan mobilitas pembawa muatan yang sangat tinggi (Dupuis, 2013):

- **Sistem Arsenida dan Fosfida:** Galium arsenida (GaAs), galium fosfida (GaP), indium fosfida (InP pada wafer berdiameter hingga 150 mm), paduan terner aluminium galium arsenida (AlGaAs), indium galium fosfida (InGaP), serta paduan kuaterner aluminium galium indium fosfida (AlGaInP) dan indium galium arsenida fosfida (InGaAsP) (Kawai et al., 1984; Miccoli et al., 2024).

- **Sistem Nitrida Ber-celah Pita Lebar (III-Nitrides):** Galium nitrida (GaN), aluminium nitrida (AlN), indium nitrida (InN), aluminium galium nitrida (AlGaN), serta indium galium nitrida (InGaN) yang menjadi terobosan besar dalam teknologi pencahayaan padat sejak awal dekade 1990-an (Fotiadis et al., 1990; Nakamura et al., 1993).

- **Sistem Antimonida dan Bismutida:** Lapisan tipis berbasis antimonida (Sb) seperti erbium monoantimonida (Norris et al., 2012) serta paduan bismutida terner GaAs(1−z)Bi(z) untuk rekayasa penyempitan celah pita energi pada laser inframerah dan sel surya multi-junction (Mawst et al., 2021).

> **2. Senyawa Golongan II–VI, Golongan IV, dan Material Perovskit**

Selain semikonduktor III–V, reaktor MOCVD juga berhasil diadaptasi untuk menumbuhkan sistem material semikonduktor lainnya:

- **Semikonduktor Golongan II–VI dan Kalkogenida:** Lapisan tipis kadmium telurida (CdTe), kadmium klorida (CdCl₂), merkuri kadmium telurida (CdHgTe / CMT), seng sulfida (ZnS), serta lapisan penyerap Copper Indium Selenide (CuInSe₂ / CIS) (Mullin et al., 1984; Barrioz et al., 2007; Choi, 2012).

- **Epitaksi Golongan IV dan Integrasi Heterogen:** Lapisan kristal tunggal germanium (Ge) yang ditumbuhkan secara epitaksial di atas substrat GaAs maupun substrat silikon (Si) menggunakan prekursor isobutylgermane (Kim et al., 2017; Kim et al., 2018), serta paduan Si-Ge-Sn (Grützmacher et al., 2023).

- **Lapisan Tipis Perovskit Oksida:** Melalui modifikasi reaktor MOCVD suhu rendah yang dikustomisasi, lapisan tipis perovskit oksida kompleks berhasil ditumbuhkan untuk integrasi sel surya tandem perovskit/III–V (Lo Presti et al., 2022; Schygulla et al., 2022).

> **3. Lapisan Oksida Logam dan Dielektrik Ber-celah Pita Ultra-Lebar**

MOCVD juga digunakan untuk mendeposisikan lapisan oksida konduktif transparan (TCO), dielektrik gerbang, dan semikonduktor ber-celah pita ultra-lebar (ultra-wide bandgap):

- **Galium Oksida (β-Ga₂O₃ dan Ga₂O₃ Amorf):** Lapisan epitaksial β-Ga₂O₃ dengan laju pertumbuhan tinggi (\>4,3 μm/jam) pada substrat Ga₂O₃ (001) (Yu et al., 2024; Meng et al., 2024), serta film Ga₂O₃ amorf ultra-halus pada templat Si/SiO₂ pada suhu 510 °C untuk pandu gelombang optik (Han et al., 2025).

- **Seng Oksida (ZnO) dan Oksida Transisi:** Lapisan tipis ZnO murni maupun ZnO terdoping boron (ZnO:B) sebagai lapisan jendela transparan pada sel surya, kromium oksida (Cr₂O₃), kadmium oksida (CdO), titanium dioksida (TiO₂) untuk sel surya tersensitisasi zat warna dan fotonik terpola, serta oksida tanah jarang (rare-earth oxides) (Carta et al., 2005; Nam et al., 2012; Milanov et al., 2008).

> **4. Struktur Kuantum Berlapis dan Nanostruktur Berdimensi Rendah**

Kendali laju aliran gas dalam hitungan detik memungkinkan MOCVD menyusun arsitektur kuantum berskala nanometer:

- **Sumur Kuantum Ganda (Multi-Quantum Wells / MQW) dan Superlattice:** Tumpukan lapisan ultra-tipis bergantian seperti InGaN/GaN, AlGaAs/GaAs, AlGaInP/GaInP, serta struktur terkompensasi regangan (strain-compensated MQW) InGaAs/GaAsP (Yu et al., 2003).

- **Titik Kuantum (Quantum Dots / QDs) dan Dot-in-Well (DWELL):** Penumbuhan mandiri (self-assembled) titik kuantum InAs/GaAs, InGaAs/GaAs, dan titik kuantum berbasis InP untuk pemancar foton tunggal kuantum dan laser berarus ambang rendah (Liu et al., 2016; White et al., 2025).

- **Kawat Nano (Nanowires) dan Nanoflowers:** Struktur kawat nano inti-kulit (core-shell) InGaN/GaN di atas substrat kaca amorf (Johar et al., 2020), kawat nano ZnO, serta morfologi nanoflowers indium nitrida (InN) (Kang et al., 2006).

D.  **Sifat-sifat**

Lapisan tipis dan struktur heterojungsi yang dihasilkan melalui proses MOCVD memiliki karakteristik struktural, elektrikal, dan optik yang sangat unggul dibandingkan teknik deposisi konvensional (Noor et al., 2026):

- **Kemurnian Kristal Tinggi dan Densitas Cacat Rendah:** Penggunaan prekursor organologam dan hidrida berkemurnian ultra-tinggi dalam ruang reaksi vakum rendah yang bersih menghasilkan lapisan epitaksial dengan tingkat pengotor latar belakang yang sangat rendah. Melalui rekayasa lapisan penyangga bergradasi (graded buffer layers) maupun lapisan nukleasi AlN/GaP, kerapatan dislokasi ulir (threading dislocations) dapat ditekan secara signifikan bahkan saat ditumbuhkan di atas substrat tak sepadan kisi seperti silikon (Si) atau safir (Grassman et al., 2015; Lee et al., 2012).

- **Ketajaman Batas Antarmuka (Abrupt Heterointerfaces):** Sistem pergantian aliran gas yang cepat (fast gas-switching manifold) menghasilkan transisi komposisi kimia yang sangat tajam dalam skala atomik antar-lapisan berbeda. Ketajaman antarmuka ini meminimalkan kekasaran antarmuka dan rekombinasi non-radiatif pembawa muatan (Noor et al., 2026).

- **Keseragaman Ketebalan dan Komposisi Skala Wafer:** Rotasi susceptor berkecepatan terkontrol serta desain injektor gas multi-saluran (seperti teknologi Planetary Reactor) menghasilkan keseragaman ketebalan lapisan (thickness uniformity) dan homogenitas rasio paduan terner/kuaterner di seluruh permukaan wafer berdiameter besar hingga 150 mm atau lebih (Miccoli et al., 2024).

- **Sifat Transportasi Elektron Unggul (Mobilitas Tinggi dan 2DEG):** Pada struktur heterojungsi AlGaN/GaN maupun AlN/GaN, ketajaman antarmuka dan pemisahan spasial antara pembawa muatan dengan atom dopan terionisasi membentuk kanal Two-Dimensional Electron Gas (2DEG) dengan kerapatan pembawa muatan lembar mencapai 1,1 × 10¹³ cm⁻², mobilitas elektron 1480 cm² V⁻¹ s⁻¹, serta tegangan tembus (breakdown voltage) tinggi (100–200 V) (Godejohann et al., 2017; Wu et al., 2001).

- **Sifat Optik Terkendali dan Efisiensi Kuantum Tinggi:** Rekayasa celah pita energi (bandgap engineering) melalui pengaturan fraksi mol paduan (misalnya fraksi In pada InGaN atau Bi pada GaAsBi) memungkinkan penyetelan panjang gelombang emisi cahaya secara presisi dari spektrum ultraviolet jauh (221 nm), cahaya tampak, hingga inframerah gelombang panjang (9–10 μm), disertai efisiensi kuantum internal (IQE) hingga 76,1% pada kawat nano GaN dan efisiensi kuantum eksternal (EQE) puncak mencapai 85% pada sel surya epitaksial (Shakir et al., 2024; Sun et al., 2022; Kim et al., 2017).

- **Kestabilan Termal dan Cakupan Konformal:** Lapisan nitrida dan oksida yang ditumbuhkan via MOCVD mempertahankan stabilitas struktur dan kelistrikan pada suhu operasi di atas 300 °C tanpa degradasi profil difusi unsur, serta mampu melapisi geometri tiga dimensi yang rumit secara konformal (Godejohann et al., 2017; Siriwongrungson et al., 2007).

E.  **Aplikasi**

Kombinasi presisi tingkat atomik, kualitas kristal yang tinggi, dan kemampuan produksi massal menjadikan MOCVD sebagai teknologi kunci pada berbagai sektor industri elektronika, energi, komunikasi, dan kuantum (Noor et al., 2026):

**1. Sel Surya Efisiensi Tinggi (Photovoltaic Cells)**

MOCVD merupakan metode standar industri untuk memfabrikasi sel surya sambungan ganda maupun sambungan banyak (multi-junction solar cells) berbahan semikonduktor III–V seperti InGaP/InGaAs/Ge dan GaAsP/Si (Kotamraju et al., 2019; Grassman et al., 2015). Melalui penumbuhan lapisan penyesuai kisi (lattice-matched) dan sambungan terowongan (tunnel junctions) beresistansi rendah, sel surya III–V hasil MOCVD mampu melampaui efisiensi konversi daya 30% di bawah konsentrator cahaya dan mencapai 35,9% pada arsitektur sel tandem tiga-sambungan III–V//Si, menjadikannya sumber energi utama bagi satelit luar angkasa, wahana antariksa, dan pembangkit fotovoltaik terkonsentrasi (Takamoto et al., 1997; Schygulla et al., 2022). Selain itu, MOCVD juga digunakan untuk memfabrikasi sel surya film tipis kalkogenida CuInSe₂ (CIS) secara terpadu dalam satu rangkaian reaktor (Irvine et al., 2008).

**2. Transistor Mobilitas Elektron Tinggi (High Electron Mobility Transistors / HEMTs)**

Struktur heterojungsi AlGaN/GaN dan AlN/GaN yang ditumbuhkan dengan MOCVD di atas substrat SiC atau Si dimanfaatkan untuk memproduksi transistor HEMT berkecepatan ultra-tinggi dan berdaya besar (Dubey et al., 2022; Godejohann et al., 2017). Karena memiliki rapat daya RF 5–10 W/mm, medan listrik kritis sekitar 3,5 MV/cm, derau rendah, dan ketahanan radiasi tinggi, perangkat HEMT hasil MOCVD diaplikasikan secara luas pada penguat daya stasiun pemancar jaringan 5G/6G, sistem radar pertahanan dan dirgantara, pengisi daya cepat (*fast charging*), serta sistem elektronika daya pada kendaraan listrik (Islam et al., 2022).

**3. Dioda Pemancar Cahaya (Light-Emitting Diodes / LEDs dan Micro-LEDs)**

Penumbuhan struktur sumur kuantum ganda InGaN/GaN dan AlGaInP/GaInP melalui MOCVD mendominasi produksi global lampu penerangan padat (solid-state lighting), lampu otomotif, pencahayaan hortikultura, dan lampu latar layar (Nakamura et al., 1994; Tsao et al., 2017). Pada generasi tampilan mutakhir, MOCVD memungkinkan penumbuhan konformal dan pasivasi dinding samping (sidewall passivation) pada piksel micro-LED berukuran mikrometer untuk layar beresolusi ultra-tinggi, perangkat augmented/virtual reality (AR/VR), serta LED berbasis kawat nano fleksibel (Park et al., 2022; Anwar et al., 2022).

**4. Dioda Laser Semikonduktor (Laser Diodes / LDs)**

MOCVD digunakan secara luas untuk menumbuhkan struktur aktif laser semikonduktor berbasis sumur kuantum dan titik kuantum (seperti laser titik kuantum InAs/GaAs di atas substrat silikon pada panjang gelombang telekomunikasi 1,28 μm serta laser tampak AlGaInP/GaInP) (Lee et al., 2012; Shieh et al., 2000). Berkas cahaya koheren dan berdensitas daya tinggi dari dioda laser ini dimanfaatkan dalam jaringan komunikasi serat optik berkecepatan tinggi, pemindai LiDAR kendaraan otonom, manufaktur aditif presisi, bedah medis, hingga sistem penyimpanan data optik (Pinkerton, 2016; Müller et al., 2006).

**5. Sirkuit Terpadu Fotonik (Photonic Integrated Circuits / PICs) dan Teknologi Kuantum**

Pada bidang fotonik terpadu, MOCVD memungkinkan integrasi monolitik maupun heterogen berbagai komponen optik aktif dan pasif—meliputi laser kaskade kuantum (Quantum Cascade Lasers / QCL pada panjang gelombang inframerah λ ≈ 9 μm), modulator elektro-optik, pandu gelombang Ga₂O₃, dan fotodetektor—di atas satu keping cip (Sun et al., 2022; Han et al., 2025). Platform PIC ini menjadi fondasi bagi pusat data berkapasitas besar, komputasi kecerdasan buatan (AI), sensor gas dan pemantauan lingkungan, sistem komunikasi ruang bebas, serta perangkat komputasi dan kriptografi kuantum optik (Zhou et al., 2023; Curl et al., 2010).

**Daftar Pustaka**

Anwar, A. R., Sajjad, M. T., Johar, M. A., Hernández-Gutiérrez, C. A., Usman, M., & Łepkowski, S. (2022). Recent progress in micro-LED-based display technologies. *Laser & Photonics Reviews, 16*(6), 2100427.

Barrioz, V., Irvine, S., Jones, E., Rowlands, R., & Lamb, D. (2007). In situ deposition of cadmium chloride films using MOCVD for CdTe solar cells. *Thin Solid Films, 515*(15), 5808–5813.

Bohlemann, C. Y., Flötotto, A., Paszuk, A., Nandy, M., Großmann, M., Romanyuk, O., Hanke, K. D., Gieß, A., Kleinschmidt, P., & Runge, E. (2024). Surface structure of MOVPE-prepared As-modified Si (100) substrates. *Applied Surface Science, 675*, 160879.

Bohr, M. T., & Young, I. A. (2017). CMOS scaling trends and beyond. *IEEE Micro, 37*(6), 20–29.

Carta, G., Natali, M., Rossetto, G., Zanella, P., Salmaso, G., Restello, S., Rigato, V., Kaciulis, S., & Mezzi, A. (2005). A comparative study of Cr₂O₃ thin films obtained by MOCVD using three different precursors. *Chemical Vapor Deposition, 11*(8–9), 375–380.

Choi, I.-H. (2012). The preparation of a CuInSe₂ solar cell by metal organic chemical vapor deposition. *Thin Solid Films, 525*, 137–140.

Curl, R. F., Capasso, F., Gmachl, C., Kosterev, A. A., McManus, B., Lewicki, R., Pusharsky, M., Wysocki, G., & Tittel, F. K. (2010). Quantum cascade lasers in chemical physics. *Chemical Physics Letters, 487*(1–3), 1–18.

Davies, J. I., Johnson, A. D., Pelzel, R. I., Geen, M. D., Joel, A. M., & Lim, S. W. (2023). MOVPE and its future production challenges. *Journal of Crystal Growth, 605*, 127031.

Dubey, S. K., Mishra, M., & Islam, A. (2022). Characterization of AlGaN/GaN based HEMT for low noise and high frequency application. *International Journal of Numerical Modelling: Electronic Networks, Devices and Fields, 35*(1), e2932.

Dupuis, R. D. (2013). III-V semiconductor quantum-well devices grown by metalorganic chemical vapor deposition. *Proceedings of the IEEE, 101*(10), 2188–2199.

Fotiadis, D. I., Kieda, S., & Jensen, K. F. (1990). Transport phenomena in vertical reactors for metalorganic vapor phase epitaxy: I. Effects of heat transfer characteristics, reactor geometry, and operating conditions. *Journal of Crystal Growth, 102*(3), 441–470.

Fujii, T., Hiraki, T., Aihara, T., Nishi, H., Takeda, K., Sato, T., Kakitsuka, T., Tsuchizawa, T., & Matsuo, S. (2021). Development of an epitaxial growth technique using III-V on a Si platform for heterogeneous integration of membrane photonic devices on Si. *Applied Sciences, 11*(4), 1801.

Godejohann, B. J., Ture, E., Müller, S., Prescher, M., Kirste, L., Aidam, R., Polyakov, V., Brückner, P., Breuer, S., & Köhler, K. (2017). AlN/GaN HEMTs grown by MBE and MOCVD: Impact of Al distribution. *Physica Status Solidi (b), 254*(8), 1600715.

Grassman, T. J., Chmielewski, D. J., Carnevale, S. D., Carlin, J. A., & Ringel, S. A. (2015). GaAs₀.₇₅P₀.₂₅/Si dual-junction solar cells grown by MBE and MOCVD. *IEEE Journal of Photovoltaics, 6*(1), 326–331.

Grützmacher, D., Concepción, O., Zhao, Q.-T., & Buca, D. (2023). Si-Ge-Sn alloys grown by chemical vapour deposition: A versatile material for photonics, electronics, and thermoelectrics. *Applied Physics A, 129*(3), 235.

Gupta, B., Hossain, M. A., Riaz, A., Sharma, A., Zhang, D., Tan, H. H., Jagadish, C., Catchpole, K., Hoex, B., & Karuturi, S. (2022). Recent advances in materials design using atomic layer deposition for energy applications. *Advanced Functional Materials, 32*(3), 2109105.

Han, Y., Chen, W., Jiao, T., Yu, H., Zhang, Z., Dong, X., Zhang, Y., & Zhang, B. (2025). Silicon-based gallium oxide optical waveguide fabricated by MOCVD. *Vacuum, 238*, 114221.

Hidayat, W., & Usman, M. (2024). Applications of molecular beam epitaxy in optoelectronic devices: An overview. *Physica Scripta, 99*(11), 112002.

Irvine, S., Barrioz, V., Lamb, D., Jones, E., & Rowlands-Jones, R. (2008). MOCVD of thin film photovoltaic solar cells—Next-generation production technology? *Journal of Crystal Growth, 310*(23), 5198–5203.

Islam, N., Mohamed, M. F. P., Khan, M. F. A. J., Falina, S., Kawarada, H., & Syamsul, M. (2022). Reliability, applications and challenges of GaN HEMT technology for modern power devices: A review. *Crystals, 12*(11), 1581.

Johar, M. A., Song, H.-G., Waseem, A., Hassan, M. A., Bagal, I. V., Cho, Y.-H., & Ryu, S.-W. (2020). Universal and scalable route to fabricate GaN nanowire-based LED on amorphous substrate by MOCVD. *Applied Materials Today, 19*, 100541.

Juergensen, H. (2001). MOCVD technology in research, development and mass production. *Materials Science in Semiconductor Processing, 4*(6), 467–474.

Kang, T.-T., Liu, X., Zhang, R. Q., Hu, W. G., Cong, G., Zhao, F.-A., & Zhu, Q. (2006). InN nanoflowers grown by metal organic chemical vapor deposition. *Applied Physics Letters, 89*(7), 071113.

Kawai, H., Kaneko, K., & Watanabe, N. (1984). Photoluminescence of AlGaAs/GaAs quantum wells grown by metalorganic chemical vapor deposition. *Journal of Applied Physics, 56*(2), 463–467.

Khanna, V. K. (2014). *Fundamentals of Solid-State Lighting: LEDs, OLEDs, and Their Applications in Illumination and Displays*. CRC Press.

Kim, Y., Kim, K., Kim, C. Z., Jung, S. H., Kang, H. K., Park, W.-K., & Lee, J. (2017). Highly efficient epitaxial Ge solar cells grown on GaAs (001) substrates by MOCVD using isobutylgermane. *Solar Energy Materials and Solar Cells, 166*, 127–131.

Kim, Y., Kim, K., Lee, J., Kim, C. Z., Kang, H. K., & Park, W.-K. (2018). Epitaxial Ge solar cells directly grown on Si (001) by MOCVD using isobutylgermane. *Journal of the Korean Physical Society, 72*(6), 633–638.

Kotamraju, S., Sukeerthi, M., & Puthanveettil, S. E. (2019). Modeling of InGaP/InGaAs-GaAsP/Ge multiple quantum well solar cell to improve efficiency for space applications. *Solar Energy, 186*, 328–334.

Lee, A., Jiang, Q., Tang, M., Seeds, A., & Liu, H. (2012). Continuous-wave InAs/GaAs quantum-dot laser diodes monolithically grown on Si substrate with low threshold current densities. *Optics Express, 20*(20), 22181–22187.

Liu, H., Wang, Q., Chen, J., Liu, K., & Ren, X. (2016). MOCVD growth and characterization of multi-stacked InAs/GaAs quantum dots on misoriented Si (100) emitting near 1.3 μm. *Journal of Crystal Growth, 455*, 168–171.

Lo Presti, F., Pellegrino, A. L., & Malandrino, G. (2022). Metal-organic chemical vapor deposition of oxide perovskite films: A facile route to complex functional systems. *Advanced Materials Interfaces, 9*(14), 2102501.

Ludowise, M. J. (1985). Metalorganic chemical vapor deposition of III-V semiconductors. *Journal of Applied Physics, 58*(8), R31–R55.

Lundstrom, M. S., & Alam, M. A. (2022). Moore's law: The journey ahead. *Science, 378*(6621), 722–723.

Manasevit, H. M., & Simpson, W. I. (1969). The use of metal-organics in the preparation of semiconductor materials: I. Epitaxial gallium-V compounds. *Journal of the Electrochemical Society, 116*(12), 1725.

Manasevit, H. M. (1972). The use of metalorganics in the preparation of semiconductor materials: Growth on insulating substrates. *Journal of Crystal Growth, 13–14*, 306–314.

Maury, F. (1995). Recent trends in the selection of metal-organic precursors for MOCVD process. *Journal de Physique IV, 5*(C5), C5-449–C5-463.

Mawst, L. J., Kim, H., Smith, G., Sun, W., & Tansu, N. (2021). Strained-layer quantum well materials grown by MOCVD for diode laser application. *Progress in Quantum Electronics, 75*, 100303.

Meng, L., Yu, D., Huang, H.-L., Chae, C., Hwang, J., & Zhao, H. (2024). MOCVD growth of β-Ga₂O₃ on (001) Ga₂O₃ substrates. *Crystal Growth & Design, 24*(9), 3737–3745.

Miccoli, I., Simkus, G., Larhirb, H., Korst, T., Mukinovic, M., Holzwarth, J., & Heuken, M. (2024). Enabling MOCVD production on next generation 150 mm Indium Phosphide wafer size. *Journal of Crystal Growth, 643*, 127793.

Milanov, A. P., Fischer, R. A., & Devi, A. (2008). Synthesis, characterization, and thermal properties of homoleptic rare-earth guanidinates: Promising precursors for MOCVD and ALD of rare-earth oxide thin films. *Inorganic Chemistry, 47*(23), 11405–11416.

Müller, G. J., Berlien, P., & Scholz, C. (2006). The medical laser. *Medical Laser Application, 21*(2), 99–108.

Mullin, J. B., Irvine, S. J. C., & Tunnicliffe, J. (1984). MOVPE of narrow gap II-VI compounds. *Journal of Crystal Growth, 68*(1), 214–222.

Nakamura, S., Senoh, M., & Mukai, T. (1993). P-GaN/N-InGaN/N-GaN double-heterostructure blue-light-emitting diodes. *Japanese Journal of Applied Physics, 32*(1A), L8.

Nakamura, S., Mukai, T., & Senoh, M. (1994). Candela-class high-brightness InGaN/AlGaN double-heterostructure blue-light-emitting diodes. *Applied Physics Letters, 64*(13), 1687–1689.

Nam, S. H., Hyun, J.-S., & Boo, J.-H. (2012). Synthesis of TiO₂ thin films using single molecular precursors by MOCVD method for dye-sensitized solar cells application and study on film growth mechanism. *Materials Research Bulletin, 47*(9), 2717–2721.

Noor, Z., Usman, M., Ali, S., Naveed, A., Hafeez, A., & Ali, A. (2026). MOCVD growth of next-generation III–V semiconductor devices: In review. *Photonics, 13*(3), 273.

Norris, K. J., Lohn, A. J., Onishi, T., Coleman, E., Wong, V., Shakouri, A., Tompa, G. S., & Kobayashi, N. P. (2012). MOCVD growth of erbium monoantimonide thin film and nanocomposites for thermoelectrics. *Journal of Electronic Materials, 41*(5), 971–976.

Park, J., Baek, W., Geum, D.-M., & Kim, S. (2022). Understanding the sidewall passivation effects in AlGaInP/GaInP micro-LED. *Nanoscale Research Letters, 17*(1), 29.

Pinkerton, A. J. (2016). Lasers in additive manufacturing. *Optics & Laser Technology, 78*, 25–32.

Saxena, P., Srivastava, P., & Srivastava, A. (2025). MOCVD/MOVPE epitaxy of group III-V nitride with atomistic prospective & cost effectiveness. *Journal of Crystal Growth, 650*, 127975.

Schygulla, P., Müller, R., Lackner, D., Höhn, O., Hauser, H., Bläsi, B., Predan, F., Benick, J., Hermle, M., Glunz, S. W., & Dimroth, F. (2022). Two-terminal III-V//Si triple-junction solar cell with power conversion efficiency of 35.9% at AM1.5g. *Progress in Photovoltaics: Research and Applications, 30*(8), 869–879.

Sengupta, S., Aggarwal, R., & Raula, M. (2023). A review on chemical bath deposition of metal chalcogenide thin films for heterojunction solar cells. *Journal of Materials Research, 38*(1), 142–153.

Seshan, K. (2012). *Handbook of Thin Film Deposition*. William Andrew.

Shakir, S. W., Usman, M., Habib, U., Ali, S., & Mustafa, L. (2024). High-power and high-efficiency 221 nm AlGaN far ultraviolet laser diodes. *ECS Journal of Solid State Science and Technology, 13*(7), 076001.

Shieh, H. M., Fu, R. J., Lu, T.-C., & Chen, L.-R. (2000). High-performance GaInP/AlGaInP visible laser diodes grown by multiwafer MOCVD. *Proceedings of SPIE, 3945*, 214–219.

Siriwongrungson, V., Alkaisi, M. M., & Krumdieck, S. P. (2007). Step coverage of thin titania films on patterned silicon substrate by pulsed-pressure MOCVD. *Surface and Coatings Technology, 201*(22–23), 8944–8949.

Stringfellow, G. B. (1999). *Organometallic Vapor-Phase Epitaxy: Theory and Practice*. Elsevier.

Sun, Y., Yin, R., Zhang, J., Liu, J., Fei, T., Li, K., Guo, K., Jia, Z., Liu, S., & Lu, Q. (2022). High-performance quantum cascade lasers at λ \~ 9 μm grown by MOCVD. *Optics Express, 30*(21), 37272–37280.

Takamoto, T., Ikeda, E., Kurita, H., Ohmori, M., Yamaguchi, M., & Yang, M.-J. (1997). Two-terminal monolithic In₀.₅Ga₀.₅P/GaAs tandem solar cells with a high conversion efficiency of over 30%. *Japanese Journal of Applied Physics, 36*(10R), 6215.

Thompson, A. G. (1997). MOCVD technology for semiconductors. *Materials Letters, 30*(4), 255–263.

Tsao, J. Y., Wierer, J. J., Rohwer, L. E., Coltrin, M. E., Crawford, M. H., Simmons, J. A., Hung, P.-C., Saunders, H., Sizov, D. S., & Bhat, R. (2017). Ultra-efficient solid-state lighting: Likely characteristics, economic benefits, technological approaches. In *III-Nitride Based Light Emitting Diodes and Applications* (pp. 11–28). Springer.

White, R. C., Kim, B., Wang, Y., Dhingra, P., & Lee, M. L. (2025). InP quantum dot lasers: From growth to devices. *Optical Materials Express, 16*(1), 32–54.

Wright, P., Crosbie, M., Lane, P., Williams, D., Jones, A., Leedham, T., & Davies, H. (2002). Metal organic chemical vapor deposition (MOCVD) of oxides and ferroelectric materials. *Journal of Materials Science: Materials in Electronics, 13*(11), 671–678.

Wu, Y.-F., Kapolnek, D., Ibbetson, J. P., Parikh, P., Keller, B. P., & Mishra, U. K. (2001). Very-high power density AlGaN/GaN HEMTs. *IEEE Transactions on Electron Devices, 48*(3), 586–590.

Yu, D. S., Meng, L., & Zhao, H. (2024). MOCVD growth of β-Ga₂O₃ with fast growth rates (\>4.3 μm/h), low controllable doping, and superior transport properties. *Applied Physics Letters, 125*(24), 242106.

Yu, Y., Qin, X., Huang, B., Wei, J., Zhou, H., Pan, J., Chen, W., Qi, Y., Zhang, X., & Ren, Z. (2003). MOCVD growth of strain-compensated multi-quantum wells light emitting diode. *Vacuum, 69*(4), 489–493.

Zhou, X., Zhai, L., & Liu, J. (2023). Epitaxial quantum dots: A semiconductor launchpad for photonic quantum technologies. *Photonics Insights, 1*(2), R07.

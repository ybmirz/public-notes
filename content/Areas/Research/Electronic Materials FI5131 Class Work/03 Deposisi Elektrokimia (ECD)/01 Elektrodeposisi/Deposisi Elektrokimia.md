---
title: Deposisi Elektrokimia
description: "Deposisi elektrokimia: sel elektrolisis dan komponennya, aturan reaksi di anoda dan katoda, mekanisme transport massa, transfer muatan, nukleasi, dan penumbuhan lapisan, serta aplikasi, kelebihan, dan kekurangannya."
authors:
- name: Matthew W. S. Pasoreh
  nim: '20226020'
course: FI5131 Material Elektronik
lecturer: Prof. Dr. Eng. Mikrajuddin Abdullah, M.Si.
year: 2026
lang: id
chapter: ecd
section: Elektrodeposisi
order: 1
tags:
- fi5131-classwork
- author/20226020
- elektrodeposisi
source_file: original/20226020_MatthewWSPasoreh_ECDeposition.docx
source_sha256: a26383c98eff3b8fe64b5c46a65202fcd3de91042745ce065337edf44382733b
conversion: docx-pandoc
aliases: []
draft: false
publish: true
body_sha256: "30f1ba3adeb6c31e9304efb359fde29d9c64649c980e5bb326d44596346c9f5f"
---
**PENGERTIAN**

Proses elektrokimia terjadi pada permukaan dari elektroda dan elektrolit. Proses elektrokimia melibatkan pemisahan muatan melalui reaksi kimia. Fokus utama elektrokimia adalah membahas ion konduktor, rangkaian Listrik yang terdapat ion konduktor, dan proses fisis yang berlaku sehingga terjadi aliran arus. Sel yang memanfaatkan proses elektrokimia adalah sel elektrolisis yang menggunakan listrik untuk menghasilkan reaksi kimia dan sel volta yang menghasilkan energi listrik dari reaksi kimia, melibatkan transfer muatan.

![Skematik sel volta (Brady, 2014)](deposisi-elektrokimia-fig-01.png)

Dalam konteks deposisi elektrokimia sel yang paling utama digunakan adalah sel elektrolisis, di mana seringkali digunakan untuk pembentukan film tipis atau pelapisan melalui reaksi-reaksi kimia yang melibatkan perubahan fasa menjadi padatan, dalam hal ini perubahan fasa pada umumnya adalah dari fasa *aquoeus* menjadi padatan. Dalam proses deposisi elektrokimia, material target yang paling umum adalah logam, *alloy*, oksida logam, atau polimer konduktif.

**KOMPONEN**

Selanjutnya, secara umum komponen sel elektrolisis terdiri dari elektrolit, elektroda (anoda dan katoda), situs reaksi, sumber listrik atau energi, serta kabel penghubung elektroda dengan sumber listrik.

- Sumber energi atau sumber listrik

Reaksi pada sel elektrolisis tidak spontan, memiliki energi gibbs positif. Misal pada reaksi hidrolisis yang memiliki nilai ΔG = 237 KJ/mol. Sehingga perlu energi eksternal sehingga reaksi dapat terjadi. Dapat berupa sumber tegangan, energi cahaya pada sel fotoelektrolisis, atau lainnya.

- Elektrolit

Pada sel elektrokimia secara umum, salah satu tinjauannya adalah aliran arus, dalam hal ini ion-ion. Permukaan elektrolit dan elektroda adalah tempat reaksi kimia dalam sel elektrolisis elektrolit. Selain itu, elektrolit berfungsi sebagai pembawa muatan bebas sehingga ion-ion dapat bergerak dalam rangkaian sirkuit.

- Elektroda

Elektroda terdiri dari dua jenis, yaitu katoda, tempat terjadinya reaksi reduksi pada kedua jenis sel elektrokimia, dan anoda tempat terjadinya oksidasi. Spesifik pada sel elektrolisis, katoda adalah kutub negatif dan anoda adalah kutub positif. Elektroda merupakan *core* dari sel elektrolisis itu sendiri, karena di sanalah tempat terjadinya reaksi redoks pada sel elektrolisis.

- Kabel penghubung

Berfungsi untuk menghubungkan elektroda pada sumber listrik. Sehingga ion-ion pada sel elektrolisis dapat bergerak dalam sebuah sirkuit utuh.

- Situs reaksi

Wadah tempat terjadinya reaksi reduksi-oksidasi pada permukaan elektroda dan elektrolit.

![Skematik sel elektrolisis (Brady, 2014)](deposisi-elektrokimia-fig-02.png)

**ATURAN REAKSI**

Pada sel elektrolisis, katoda berperan sebagai kutub negatif dan anoda berperan sebagai kutub positif, maka ion-ion positif akan tertarik ke kaotda dan ion-ion negatif ke anoda. Selanjutnya pada anoda akan terjadi reaksi oksidasi dan pada katoda akan terjadi reaksi reduksi. Selanjutnya reaksi oksidasi dan reduksi ini memiliki aturan yang berkaitan dengan potensial reaksinya. Tiap-tiap reaksi oksidasi dan reduksi memiliki nilai potensialnya. Semakin besar nilai potensial reduksi, maka reaksi tersebut akan memiliki kecenderungan yang lebih besar untuk terjadi reaksi reduksi. Sementara semakin kecil nilainya, maka reaksi tersebut akan semakin cenderung ke arah oksidasi. Tiap-tiap elektroda memiliki nilai potensial reduksinya masing-masing, sehingga pada akhirnya dapat disusun deretan kecenderungan suatu logam untuk mengalami reduksi atau oksidasi, kita mengetahuinya sebagai deret volta.

![Deret volta (CSNU, 2025) (Selftution, 2025)](deposisi-elektrokimia-fig-03.jpeg)

Logam-logam yang berada pada sisi atas deret ini cenderung mengalami reaksi oksidasi. Sementara pada sisi bawah lebih cenderung mengalami reaksi reduksi dan sangat sulit teroksidasi. Dari aturan-aturan ini, maka akan turun aturan-aturan reaksi di anoda dan katoda pada sel elektrolisis. Hal yang menjadi tinjauan pada anoda adalah jenis elektroda dan elektrolit yang digunakan. Pada anoda terjadi reaksi oksidasi. Jika elektroda yang digunakan merupakan elektroda inert (pada umumnya C, Pt, Au), maka reaksi di bawah inilah yang akan terjadi.

Elektrolit mengandung ion halida (golongan 17) :

$$2X_{(aq)}^{-} \rightarrow {X_{2}}_{(g)} + 2e^{-}$$

$$2{Cl}_{(aq)}^{-} \rightarrow {{Cl}_{2}}_{(g)} + 2e^{-}$$

Elektrolit yang bersifat basa :

$$4{OH}_{(aq)}^{-} \rightarrow {{2H}_{2}O}_{(l)} + {O_{2}}_{(g)} + 4e^{-}$$

Elektrolit yang mengandung ion-ion oksida :

$$2H_{2}O_{(l)} \rightarrow 4H_{(aq)}^{+} + {O_{2}}_{(g)} + 4e^{-}$$

Jika elektroda tak inert maka reaksi yang terjadi adalah oksidasi elektroda.

$$Cu_{(s)} \rightarrow Cu_{(aq)}^{2 +} + 2e^{-}$$

$${Zn}_{(s)} \rightarrow {Zn}_{(aq)}^{2 +} + 2e^{-}$$

Sementara pada katoda tinjauan hanya memperhatikan elektrolit yang digunakan. Tidak memperhatikan elektroda yang digunakan kecuali jika elektroda.

Elektrolit asam :

$$2H_{(aq)}^{+} + 2e^{-} \rightarrow {H_{2}}_{(g)}$$

Elektrolit larutan ion golongan 1, 2, 3, Al, Ti, dan Mn :

$$2H_{2}O_{(l)} + 2e^{-} \rightarrow {H_{2}}_{(g)} + 2OH_{(aq)}^{-}$$

Elektrolit lelehan ion golongan 1, 2, 3 :

$${Na}_{(aq)}^{+} + e^{-} \rightarrow {Na}_{(s)}$$

$${Mg}_{(aq)}^{2 +} + {2e}^{-} \rightarrow {Mg}_{(s)}$$

$${Al}_{(aq)}^{3 +} + {3e}^{-} \rightarrow {Al}_{(s)}$$

Elektrolit larutan ion selain golongan 1, 2, 3, Al, Ti, dan Mn :

$$Cu_{(aq)}^{2 +} + 2e^{-} \rightarrow \ Cu_{(s)}$$

**MEKANISME**

Secara umum, elektrodeposisi bukan sekedar ion menempel ke permukaan logam, tetapi ada tahapan fisika dan kimia yang berlangusng secara berurutan atau bersamaan di sekitar antarmuka elektroda dan elektrolit di mana reaksi utama terjadi. Adapun mekanismenya meliputi transport massa, transfer muatan, nukleasi, serta penumbuhan lapisan atau kristal.

- Transport massa

Pertama ada transport massa menuju permukaan elektroda. Di sini ion terlarut bergerak menuju permukaan elektroda dengan 3 mekanisme utama yaitu migrasi ion melalui gaya tarik-menarik medan listrik antara katoda dan anoda (ini sederhananya adalah gaya Coulomb). Selanjutnya migrasi ion menyebabkan gradien konsentrasi sehingga akan terjadi mekanisme difusi. Mekanisme ketiga adalah konveksi akibat pergerakan fluida yang disebabkan oleh beberapa hal seperti pengadukan mekanis, aliran larutan, gelembung gas, serta perbedaan densitas atau perbedaan temperatur. Secara matematis migrasi ion dalam sel dinyatakan oleh persamaan berikut :

$$j_{i} = - D_{i}\nabla C_{i} - \frac{z_{i}F}{RT}D_{i}C_{i}\nabla\phi + C_{i}\overrightarrow{v}$$

Suku pertama adalah suku yang menyatakan difusi akibat gradien konsentrasi dengan $D_{i}$ adalah koefisien difusi. Suku kedua adalah suku migrasi akibat medan listrik, dan ini adalah suku yang paling umum dikenal sebagai gaya interaksi antara elektroda dengan muatan ion. Terakhir suku ketiga adalah konveksi akibat gerak makroskopik fluida.

- Transfer muatan

Di dekat permukaan katoda ion logam (terlarut), ia dikelilingi oleh molekul pelarutnya atau bisa juga ligan. Selubung molekul pelarut akan terlepas sebagian sehingga ada bagian dari ion terlarut yang tidak tertutupi oleh selubung yang dibentuk pelarut dan di sini ion tersebut akan menerima elektron dari katoda dan mengalami reaksi reduksi.

$$A_{(aq)}^{n +} + ne^{-} \rightarrow A_{(s)}$$

Kecepatan tahap ini sangat dipengaruhi *overpotential* yaitu selisih antara potensial elektroda yang sebenarnya dan potensial kesetimbangannya menurut persamaan Nernst.

$$E = E^{o} - \frac{RT}{nF}\ln\frac{\lbrack prod\rbrack}{\lbrack reac\rbrack}$$

Di mana $E$ adalah potensial selnya, $E^{o}$ adalah potensial sel standar, dengan $R$ adalah konstanta tetapan gas ideal, $T$ adalah temperatur, $F$ adalah konstanta Faraday, dan $n$ adalah jumlah mol elektron yang ditransfer.

- Nukleasi

Atom-atom yang baru tereduksi dari proses sebelumnya mula-mula bergerak bebas di permukaan hingga saling bertemu dan membentuk klaster stabil pertama yang disebut nukleus (inti). Proses ini terbagi menjadi nukleasi sesaat yaitu saat seluruh inti terbentuk hampir bersamaan pada awal proses, lalu tumbuh secara seragam. Lalu ada nukleasi progresif yaitu saat inti baru terus terbentuk sepanjang waktu deposisi dan berlangsung bersamaan dengan pertumbuhan inti yang sudah ada.

- Penumbuhan kristal atau lapisan

Setelah inti melampaui ukuran kritis, atom-atom selanjutnya akan berikatan pada inti yang ada sehingga ukuran butir akan semakin luas lalu membentuk kolom atau bisa juga menyatu menjadi lapisan film uang kontinu. Pada tahap ini ada kompetisi antara laju nukleasi dan laju pertumbuhan lapisan atau kristal dan kompetisi antara dua hal ini akan sangat menentukan struktur akhir deposit.

![](deposisi-elektrokimia-fig-04.jpeg)

Mekanisme deposisi elektrokimia

**APLIKASI, KELEBIHAN, DAN KEKURANGAN**

Deposisi elektrokimia memiliki banyak aplikasi karena ia dapat beroperasi di suhu ruang dan tidak memerlukan vakum tinggi seperti metode PVD. Teknik ini banyak digunakan misalkan pada industri manufaktur digunakan untuk proteksi terhadap korosi yaitu dengan melakukan pelapisan seng (Zn) atau paduan Zn-Ni. Selain itu metode ini digunakan juga pada bidang elektronika dan semikonduktor misalnya pengisian parit atau lubang mikro pada wafer semikonduktor dan pembuatan jalur sirkuit pada PCB. Selain itu yang paling terkenal adalah aplikasi di bidang energi, misalkan pada baterai, ia bekerja sebagai sel elektrolisis saat melakukan siklus *charging* dan bekerja sebagai sel volta ketika tidak sedang diisi daya. Selain itu produksi hidrogen melalui reaksi evolusi hidrogen-oksigen (HER/OER) juga menggunakan sel elektrolisis ini. Selain itu teknik deposisi ini memiliki kelebihan dan kekurangan. Kelebihan dari teknik deposisi elektrokimia adalah sebagai berikut :

- Peralatan relatif sederhana sehingga biaya lebih mrurah karena ia hanya memerlukan sumber daya listrik, sel atau bak elektrolit, elektroda, dan sistem pengadukan. Teknik deposisi lain seperti PVD atau CVD yang memerlukan vakum ultra tinggi atau reaktor bersuhu tinggi sehingga baik biaya pembuatan atau perawatannya akan lebih mahal.

- Selain itu sel elektrolisis dapat beroperasi di suhu yang tidak tinggi berkisar di suhu ruang hingga sekitar 80 derajat Celcius sehingga mengurangi risiko kerusakan akibat suhu tinggi.

- Kelebihan selanjutnya adalah kemampuan untuk melapisi bentuk geometri yang kompleks. Hal ini diakibatkan oleh transport massa dalam bentuk larutan ion, di mana fasa cairan akan mudah mengikuti bentuk wadahnya terlepas apapun bentuknya.

- Selanjutnya kontrol ketebalan dan laju deposisi presisi dan terukur melalui pengaturan muatan listrik total $(Q = I \cdot t)$

- Selain itu teknik deposisi ini mudah untuk diperbesar skalanya dari skala lab menjadi skala industri.

Sementara kekurangan dari teknik deposisi ini adalah sebagai berikut :

- Pertama, substrat harus bersifat konduktif agar reaksi reduksi dapat berjalan dengan lancar, dan hal ini menyebabkan perlunya perlakuan tambahan pada substrat agar sifatnya menjadi konduktif .

- Ketebalan deposit seringkali tidak merata di seluruh permukaan benda target.

- Pada sel elektrolisis ada reaksi samping yang dapat terjadi akibat pelarut yang digunakan. Misalkan pada pelarut air, reduksi ion hidrogen dapat menghasilkan gelembung gas hidrogen yang akan menurunkan efisiensi arus dan meningkatkan pH di dekat permukaan katoda, selain itu terbentuk juga hidroksida yang akan mengotori lapisan yang terbentuk.

- Selanjutnya sel elektrolisis tidak lepas dari masalah lingkungan karena beberapa elektrolit konvensional mengandung senyawa karsinogenik seperti Cr(VI).

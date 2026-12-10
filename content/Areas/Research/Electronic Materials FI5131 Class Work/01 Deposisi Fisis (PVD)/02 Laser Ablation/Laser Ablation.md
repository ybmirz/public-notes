---
title: Laser Ablation
description: Laser ablation atau ablasi laser merupakan proses pelepasan atau penghilangan sejumlah massa dari permukaan material akibat pengkopelan energi cahaya laser dengan material tersebut.
authors:
- name: Mangasi Holong Rajagukguk
  nim: '20226014'
course: FI5131 Material Elektronik
lecturer: Prof. Dr. Eng. Mikrajuddin Abdullah, M.Si.
year: 2026
lang: id
chapter: pvd
section: Laser Ablation
order: 1
tags:
- fi5131-classwork
- author/20226014
- laser-ablation
source_file: original/LASER ABLATION_REV.pdf
source_sha256: 6a6c87cc1895f073ea7288c96c2eca30fb9fb36f1e91bedf9f1b44bcbb5fc579
conversion: "pdf-reviewed"
cover_pages: 0
aliases: []
draft: false
body_sha256: "aeef0f36ceec7b9d313a3ac5c77b2c1cbc452fde993ff7f034f168fc4ec88a38"
publish: true
---
## LASER ABLATION

## a. FUNDAMENTAL LASER ABLATION

Laser ablation atau ablasi laser merupakan proses pelepasan atau penghilangan sejumlah massa dari permukaan material akibat pengkopelan energi cahaya laser dengan material tersebut. Material yang menjadi sasaran penyinaran lazim disebut sebagai material target. Ketika berkas laser diarahkan ke permukaan target, sebagian energi laser dapat dipantulkan, diteruskan, atau dihamburkan, sedangkan bagian lainnya diserap oleh material. Energi yang diserap tersebut selanjutnya memicu eksitasi elektron, pemanasan kisi kristal, pembentukan tekanan, perubahan fase, dan pada kondisi tertentu menyebabkan sebagian material terlepas dari permukaannya. Oleh karena itu, laser ablation secara umum dapat dipahami sebagai proses penghilangan massa melalui deposisi energi laser yang sangat terlokalisasi pada suatu material. Definisi ini sejalan dengan pengertian laser ablation sebagai *mass removal by coupling laser energy to a target* *material* atau penghilangan massa melalui pengkopelan energi laser pada material target.

Laser ablation berbeda dari pemanasan laser biasa. Pada pemanasan laser, energi yang diserap material hanya menyebabkan kenaikan temperatur tanpa diikuti pelepasan massa. Pada proses peleburan laser, permukaan material mengalami perubahan fase dari padat menjadi cair, tetapi material tersebut belum tentu terlepas dari target. Suatu proses baru dapat dikategorikan sebagai ablasi apabila terdapat massa yang dikeluarkan atau dipindahkan dari posisi awalnya. Material yang terlepas dapat berbentuk atom, molekul, ion, elektron, uap, plasma, klaster atom, nanopartikel, tetesan cair, fragmen padat, atau lapisan material yang terkelupas secara mekanik. Dengan demikian, laser ablation tidak dapat disederhanakan hanya sebagai proses penguapan karena pelepasan material dapat terjadi melalui beberapa mekanisme fisika yang berbeda.

Proses laser ablation dimulai ketika foton dari berkas laser berinteraksi dengan elektron di dalam material. Pada logam, energi laser terutama diserap oleh elektron bebas atau elektron konduksi. Elektron-elektron tersebut memperoleh energi dan mengalami peningkatan temperatur dalam waktu yang sangat singkat. Energi elektron kemudian dipindahkan kepada kisi kristal melalui interaksi elektron-fonon. Pada bahan semikonduktor dan dielektrik, penyerapan energi dapat berlangsung melalui eksitasi elektron dari pita valensi menuju pita konduksi. Apabila energi satu foton tidak mencukupi untuk melampaui celah energi material, eksitasi masih dapat terjadi melalui proses nonlinier seperti absorpsi multifoton dan ionisasi medan kuat, terutama ketika intensitas laser sangat tinggi. Dengan demikian, sifat elektronik dan struktur pita energi suatu material sangat menentukan bagaimana ablasi dimulai.

Pada penyinaran dengan pulsa panjang, energi elektron mempunyai waktu yang cukup untuk berpindah kepada kisi sehingga proses peleburan dan penguapan termal lebih dominan. Sebaliknya, pada pulsa ultrasingkat, khususnya pulsa femtosecond, elektron dapat mencapai temperatur yang sangat tinggi sebelum kisi kristal sempat memberikan respons termal. Keadaan ini menimbulkan kondisi nonkesetimbangan antara subsistem elektron dan subsistem kisi. Akibatnya, tekanan elektronik, gelombang tegangan, dan ketidakstabilan mekanik dapat menyebabkan pelepasan material sebelum tercapai kesetimbangan termal penuh.

Besaran yang banyak digunakan untuk menyatakan energi laser dalam proses ablasi adalah **fluence**, yaitu energi laser yang diberikan per satuan luas permukaan. Secara matematis, fluence dapat dituliskan sebagai

$$
F = \int_{-\infty}^{+\infty} I\,(t)\,dt\,,
$$

dengan $F$ menyatakan fluence dan $I(t)$ menyatakan intensitas laser sebagai fungsi waktu. Fluence umumnya dinyatakan dalam satuan joule per sentimeter persegi atau $\mathrm{J\,cm^{-2}}$. Untuk pulsa dengan intensitas rata-rata $I$ dan durasi pulsa $\tau_L$, fluence secara sederhana dapat diperkirakan menggunakan persamaan

$$
F \approx I\tau_L\,.
$$

Hubungan tersebut menunjukkan bahwa fluence dan intensitas merupakan dua besaran yang berbeda. Dua pulsa dapat mempunyai fluence yang sama, tetapi menghasilkan respons material yang sangat berbeda apabila durasi pulsanya berbeda. Sebagai contoh, pulsa dengan fluence $1\ \mathrm{J\,cm^{-2}}$ dan durasi $10\ \mathrm{ns}$ memiliki intensitas rata-rata sekitar $10^{8}\ \mathrm{W\,cm^{-2}}$. Jika fluence yang sama diberikan dalam waktu $100\ \mathrm{fs}$, intensitas rata-ratanya mencapai sekitar $10^{13}\ \mathrm{W\,cm^{-2}}$. Intensitas pulsa femtosecond dalam contoh tersebut lima orde magnitudo lebih besar daripada intensitas pulsa nanosecond. Perbedaan intensitas yang sangat besar menyebabkan mekanisme absorpsi energi, pembentukan plasma, dinamika elektron, dan mekanisme pelepasan material menjadi berbeda.

Tidak seluruh energi laser yang datang pada permukaan target diserap oleh material. Sebagian energi dapat dipantulkan, sedangkan sebagian lainnya dapat diteruskan, khususnya pada material yang bersifat transparan atau berbentuk lapisan tipis. Untuk target tebal yang transmisinya dapat diabaikan, fluence yang diserap dapat diperkirakan dengan persamaan

$$
F_{\mathrm{abs}} = (1 - R)F\,,
$$

dengan $F_{\mathrm{abs}}$ merupakan fluence yang diserap dan $R$ merupakan reflektivitas permukaan. Pada kasus yang lebih umum, hubungan antara absorptansi $A$, reflektansi $R$, dan transmitansi $T$ dapat dinyatakan sebagai

$$
A + R + T = 1\,.
$$

Energi yang telah memasuki material tidak tersebar secara seragam terhadap kedalaman. Untuk absorpsi linear pada material homogen, penurunan intensitas secara sederhana dapat didekati menggunakan hukum Beer-Lambert,

$$
I(z) = I_0 e^{-\alpha z}\,,
$$

dengan $I_0$ merupakan intensitas pada permukaan, $z$ merupakan kedalaman dari permukaan, dan $\alpha$ merupakan koefisien absorpsi material. Berdasarkan persamaan tersebut, kedalaman penetrasi optik dapat dituliskan sebagai

$$
\delta_{\mathrm{opt}} = \frac{1}{\alpha}\,.
$$

Kedalaman penetrasi optik memberikan perkiraan jarak ketika intensitas laser berkurang menjadi sekitar $1/e$ dari intensitas awalnya. Meskipun demikian, kedalaman daerah yang akhirnya mengalami pemanasan tidak selalu sama dengan kedalaman penetrasi optik. Pada logam, elektron yang tereksitasi dapat mengangkut energi ke daerah yang lebih dalam sebelum menyerahkan energinya kepada kisi. Setelah energi dipindahkan kepada kisi, konduksi termal juga memperluas daerah yang mengalami pemanasan.

Ablasi umumnya mulai teramati ketika fluence laser melampaui nilai tertentu yang disebut fluence ambang ablasi atau *ablation threshold fluence*. Kondisi sederhananya dapat dituliskan sebagai

$$
F_{\mathrm{abs}} \geq F_{\mathrm{th}}\,,
$$

dengan $F_{\mathrm{th}}$ menyatakan fluence ambang ablasi. Di bawah nilai tersebut, material mungkin hanya mengalami pemanasan, perubahan sifat optik, transformasi struktur, atau peleburan lokal tanpa pelepasan massa yang berarti. Ketika fluence telah melampaui nilai ambangnya, material mulai dilepaskan dan membentuk kawah ablasi pada permukaan target.

Fluence ambang ablasi bukan merupakan konstanta universal yang hanya bergantung pada jenis material. Nilainya turut dipengaruhi oleh panjang gelombang laser, durasi pulsa, jumlah pulsa, ukuran dan profil berkas, kekasaran permukaan, struktur mikro, densitas cacat, keadaan oksidasi, temperatur awal, serta medium di sekitar target. Ablasi akibat satu pulsa juga dapat memiliki nilai ambang yang berbeda dari ablasi multidenyut. Pada penyinaran berulang, cacat dan perubahan struktur yang ditimbulkan oleh pulsa-pulsa sebelumnya dapat meningkatkan absorpsi atau menurunkan ketahanan material. Fenomena ini dikenal sebagai efek inkubasi. Oleh karena itu, pelaporan nilai ambang ablasi harus selalu disertai kondisi eksperimen yang digunakan.

Laser ablation juga dicirikan oleh pembentukan kumpulan material yang bergerak menjauhi permukaan target. Kumpulan tersebut dikenal sebagai ablation plume. Plume dapat tersusun atas atom dan molekul netral, ion, elektron bebas, uap panas, plasma, klaster, nanopartikel, tetesan cair, dan fragmen padat. Komposisi plume bergantung pada material target, durasi pulsa, fluence, panjang gelombang, serta medium tempat proses ablasi berlangsung. Pada fluence tinggi dan pulsa nanosecond, plume umumnya mengandung uap terionisasi dan plasma yang terbentuk ketika pulsa laser masih berinteraksi dengan target. Plasma tersebut dapat menyerap, memantulkan, atau menghamburkan sebagian energi laser berikutnya sehingga energi yang mencapai permukaan target menjadi berkurang. Fenomena penghalangan energi laser oleh plasma ini disebut plasma shielding.

Pelepasan material pada laser ablation dapat berlangsung melalui evaporasi normal, pendidihan eksplosif, fragmentasi, kavitasi, dan *spallation*. Pada evaporasi normal, material menerima energi, mengalami peleburan, kemudian menguap dari permukaan. Mekanisme ini lebih menonjol ketika durasi pulsa cukup panjang sehingga transfer energi kepada kisi dan difusi panas dapat berlangsung selama penyinaran. Pada pendidihan eksplosif, lapisan cair dipanaskan dengan sangat cepat menuju keadaan metastabil yang mendekati temperatur kritis. Nukleasi uap kemudian terjadi secara masif sehingga campuran cairan dan uap terfragmentasi serta terlontar dari permukaan.

Spallation merupakan mekanisme pelepasan material yang terutama berkaitan dengan gelombang tekanan. Pemanasan yang sangat cepat menyebabkan ekspansi termal tertahan dan menghasilkan tekanan tekan yang besar. Ketika gelombang tekanan merambat menuju permukaan bebas, sebagian gelombang dapat dipantulkan sebagai gelombang tarik. Apabila tegangan tarik yang terbentuk melebihi kekuatan tarik dinamis material, lapisan tertentu dapat terpisah dari target dan terlontar sebagai lembaran atau fragmen. Mekanisme tersebut menunjukkan bahwa laser ablation tidak selalu didominasi penguapan, tetapi juga dapat berlangsung melalui kegagalan mekanik akibat gelombang tegangan.

Dalam pembahasan ablasi menggunakan pulsa ultrasingkat sering digunakan istilah **cold** **ablation**. Istilah tersebut tidak berarti bahwa material sama sekali tidak mengalami pemanasan. Cold ablation mengacu pada kondisi ketika energi laser dimasukkan dan material dilepaskan dalam waktu yang lebih singkat daripada waktu yang diperlukan panas untuk berdifusi secara luas ke daerah sekitarnya. Dalam kondisi tertentu, subsistem elektron telah memiliki energi dan tekanan tinggi, sedangkan subsistem ion atau kisi masih berada pada temperatur yang relatif lebih rendah. Pelepasan material kemudian dapat terjadi karena tekanan elektron atau ketidakstabilan mekanik sebelum keseluruhan sistem mencapai kesetimbangan termal. Kondisi tersebut menyebabkan zona terpengaruh panas atau *heat-affected zone* menjadi lebih kecil dibandingkan proses yang menggunakan pulsa lebih panjang.

Durasi pulsa memegang peranan penting dalam menentukan karakter laser ablation. Pulsa femtosecond memiliki durasi pada orde $10^{-15}\ \mathrm{s}$, pulsa picosecond pada orde $10^{-12}\ \mathrm{s}$, pulsa nanosecond pada orde $10^{-9}\ \mathrm{s}$, dan pulsa microsecond pada orde $10^{-6}\ \mathrm{s}$. Pada skala femtosecond, proses yang dominan meliputi absorpsi foton, eksitasi elektron, ionisasi multifoton, dan pembentukan elektron bebas. Pada skala picosecond mulai terjadi transfer energi dari elektron kepada kisi, transport energi elektron, pembentukan tekanan, dan awal pelelehan. Pada skala nanosecond, pelelehan, evaporasi, ekspansi plasma, dan gelombang kejut berkembang lebih lanjut. Pada skala microsecond, plume terus mengembang, material mengalami pendinginan dan kondensasi, sedangkan pada ablasi dalam cairan dapat terjadi perkembangan serta keruntuhan gelembung kavitasi.

Selain durasi pulsa, ketebalan daerah yang dipanaskan juga menentukan respons mekanik material. Dalam, daerah awal yang dipanaskan dapat digambarkan sebagai lapisan tipis dengan ketebalan karakteristik $d_T$ dan radius lateral berkas $R_L$. Pada banyak kondisi,

$$
R_L \gg d_T\,,
$$

sehingga dinamika awal dapat didekati sebagai proses satu dimensi dalam arah normal terhadap permukaan. Ketebalan daerah panas dapat berada pada skala puluhan nanometer untuk pulsa ultrasingkat, kemudian berkembang hingga skala mikrometer untuk pulsa yang lebih panjang, bergantung pada konduktivitas termal, kedalaman penetrasi optik, dan sifat transport elektron material.

Berdasarkan ketebalan daerah panas tersebut, dapat didefinisikan waktu akustik sebagai

$$
t_s = \frac{d_T}{c_s}\,,
$$

dengan $c_s$ merupakan kecepatan suara di dalam material. Apabila durasi pulsa laser jauh lebih pendek daripada waktu akustik,

$$
\tau_L \ll t_s\,,
$$

energi dimasukkan sebelum lapisan material sempat mengembang dan melepaskan tekanan. Keadaan tersebut disebut **stress confinement**. Dalam kondisi ini, tekanan yang sangat tinggi dapat terbentuk dan mendorong gelombang kejut atau spallation. Sebaliknya, apabila durasi pulsa jauh lebih panjang daripada waktu akustik,

$$
\tau_L \gg t_s\,,
$$

material mulai mengembang dan melepaskan tekanan ketika energi laser masih diberikan. Perbandingan antara durasi pulsa dan waktu akustik tersebut lebih bermakna daripada sekadar mengelompokkan pulsa sebagai pulsa pendek atau pulsa panjang, sebab masing-masing material mempunyai ketebalan daerah panas dan kecepatan suara yang berbeda.

Lingkungan tempat ablasi berlangsung turut memengaruhi mekanisme serta produk yang dihasilkan. Laser ablation dapat dilakukan dalam vakum, gas, udara, cairan, atau di bawah lapisan padat transparan. Dalam vakum, produk ablasi dapat mengembang relatif bebas karena tidak banyak mengalami tumbukan dengan partikel medium. Kondisi tersebut banyak dimanfaatkan dalam **Pulsed Laser Deposition** karena material yang terablasi dapat dipindahkan menuju substrat untuk membentuk film tipis. Dalam lingkungan gas, plume mengalami tumbukan dengan molekul gas sehingga ekspansinya melambat dan dapat terbentuk gelombang kejut, plasma sekunder, atau reaksi kimia tertentu.

Pada laser ablation dalam cairan, target ditempatkan di dalam medium seperti air, etanol, atau pelarut lainnya. Karena densitas cairan jauh lebih tinggi daripada densitas gas, ekspansi plume menjadi sangat terbatas. Kondisi ini menghasilkan tekanan tinggi, gelombang kejut, lapisan cair panas, dan gelembung kavitasi. Material yang terablasi kemudian dapat mengalami pendinginan cepat dan membentuk nanopartikel di dalam cairan. Dinamika ablasi dalam cairan sangat dipengaruhi oleh densitas, viskositas, tekanan, serta impedansi akustik medium. Perbedaan impedansi akustik antara target dan medium luar menentukan besarnya tekanan yang diteruskan, dipantulkan, atau tetap terkurung di sekitar permukaan.

Karakter laser ablation secara keseluruhan ditentukan oleh kombinasi parameter laser, sifat material, dan kondisi lingkungan. Parameter laser mencakup panjang gelombang, energi pulsa, fluence, intensitas puncak, durasi pulsa, laju pengulangan, jumlah pulsa, ukuran fokus, profil spasial, profil temporal, polarisasi, dan sudut datang. Sifat material mencakup reflektivitas, koefisien absorpsi, konduktivitas termal, kapasitas panas, densitas, kalor laten, titik lebur, titik didih, temperatur kritis, kecepatan suara, dan kekuatan tarik dinamis. Kondisi permukaan seperti kekasaran, komposisi kimia, lapisan oksida, cacat, dan struktur mikro juga memengaruhi hasil ablasi. Sementara itu, kondisi lingkungan meliputi tekanan, temperatur awal, jenis medium, densitas, viskositas, dan impedansi akustik.

Berdasarkan kompleksitas tersebut, laser ablation merupakan bidang kajian yang menghubungkan optika, fisika zat terkondensasi, termodinamika nonkesetimbangan, mekanika kontinu, mekanika fluida, dan fisika plasma. Dari sudut pandang optika, laser ablation membahas bagaimana medan elektromagnetik diserap oleh material. Dari sudut pandang fisika zat terkondensasi, laser ablation melibatkan eksitasi elektron, transfer energi elektron-fonon, dan perubahan struktur material. Dari sudut pandang termodinamika, proses ini mencakup peleburan, evaporasi, keadaan metastabil, nukleasi, dan pendidihan eksplosif. Dari sudut pandang mekanika, proses tersebut melibatkan pembentukan tekanan, gelombang kejut, tegangan tarik, dan spallation. Dari sudut pandang fisika plasma, laser ablation mencakup ionisasi, ekspansi plume, emisi optik, dan interaksi plasma dengan pulsa laser.

Laser ablation pada akhirnya dapat dipandang sebagai metode penghilangan material yang menawarkan kendali ruang dan waktu sangat tinggi. Teknologi ini memungkinkan pemrosesan material tanpa kontak mekanik, mampu bekerja pada daerah berukuran mikro hingga nano, dan dapat diterapkan pada logam, semikonduktor, dielektrik, polimer, keramik, komposit, maupun jaringan biologis. Dengan memilih panjang gelombang, fluence, intensitas, dan durasi pulsa secara tepat, mekanisme pelepasan material dapat diarahkan agar lebih bersifat termal, fotomekanik, atau fotofisik. Kemampuan tersebut menjadikan laser ablation penting dalam mikrofabrikasi, pembuatan film tipis, produksi nanomaterial, analisis unsur, rekayasa permukaan, kedokteran, dan penelitian mengenai material pada kondisi ekstrem.

## b. Mekanisme Laser Ablation

Mekanisme laser ablation merupakan serangkaian proses fisika yang mengubah energi elektromagnetik dari berkas laser menjadi energi elektronik, energi termal, tekanan, perubahan fase, dan akhirnya pelepasan material dari permukaan target. Proses tersebut tidak berlangsung melalui satu mekanisme tunggal, melainkan melalui beberapa tahap yang saling berkaitan. Tahap-tahap utamanya meliputi penyerapan energi laser, eksitasi elektron, transfer energi dari elektron kepada kisi, pembentukan tekanan, peleburan, penguapan, ionisasi, pembentukan plasma, serta pelepasan material melalui proses termal maupun mekanik. Mekanisme yang paling dominan ditentukan oleh durasi pulsa, panjang gelombang, fluence, intensitas laser, sifat optik dan termal material, serta kondisi medium di sekitar target.

### b.1. Penyerapan energi laser oleh material

Tahap pertama laser ablation adalah penyerapan energi foton oleh material target. Energi setiap foton ditentukan oleh frekuensi atau panjang gelombang laser menurut persamaan

$$
E_{\mathrm{foton}} = h\nu = \frac{hc}{\lambda}\,,
$$

dengan $h$ merupakan konstanta Planck, $\nu$ merupakan frekuensi laser, $c$ merupakan kecepatan cahaya, dan $\lambda$ merupakan panjang gelombang laser. Persamaan tersebut menunjukkan bahwa laser dengan panjang gelombang lebih pendek mempunyai energi foton yang lebih besar. Oleh karena itu, panjang gelombang laser memengaruhi jenis transisi elektronik dan kedalaman penetrasi energi di dalam material.

Ketika berkas laser mencapai permukaan target, energi laser terbagi menjadi energi yang dipantulkan, diserap, dan diteruskan. Hubungan ketiga komponen tersebut dapat dinyatakan sebagai

$$
R + A + T = 1\,,
$$

dengan $R$ merupakan reflektansi, $A$ merupakan absorptansi, dan $T$ merupakan transmitansi. Pada target logam yang cukup tebal, transmitansi biasanya sangat kecil sehingga hubungan tersebut dapat disederhanakan menjadi

$$
A \approx 1 - R\,.
$$

Dengan demikian, fluence yang diserap dapat diperkirakan sebagai

$$
F_{\mathrm{abs}} = (1 - R)F\,.
$$

Semakin besar reflektivitas permukaan, semakin kecil fraksi energi yang diserap. Namun, reflektivitas bukan besaran yang selalu tetap selama penyinaran. Pemanasan elektron, peleburan, pembentukan plasma, dan perubahan morfologi permukaan dapat mengubah sifat optik material ketika pulsa masih berlangsung. Akibatnya, penyerapan energi dalam laser ablation dapat bersifat dinamis.

Pada logam, energi laser terutama diserap oleh elektron konduksi. Elektron menyerap energi melalui interaksi dengan medan elektromagnetik laser dan mengalami peningkatan energi kinetik. Berdasarkan pendekatan Drude, elektron bebas mengalami percepatan oleh medan listrik laser, kemudian mentransfer sebagian energinya melalui tumbukan dengan elektron lain dan ion penyusun kisi. Proses absorpsi pada logam sangat dipengaruhi oleh frekuensi tumbukan elektron, densitas elektron, dan sifat dielektrik material.

Pada semikonduktor, penyerapan energi terjadi ketika elektron berpindah dari pita valensi ke pita konduksi. Jika energi foton lebih besar atau sama dengan energi celah pita $E_g$, proses absorpsi satu foton dapat terjadi secara langsung,

$$
h\nu \geq E_g\,.
$$

Jika energi satu foton lebih kecil daripada celah pita, eksitasi masih dapat berlangsung melalui absorpsi beberapa foton secara simultan. Untuk absorpsi $n$ foton, syarat energinya dapat dituliskan sebagai

$$
nh\nu \geq E_g\,.
$$

Proses multifoton menjadi penting pada laser berintensitas tinggi, khususnya pulsa femtosecond. Pada material dielektrik seperti kaca dan keramik, celah pita umumnya besar sehingga material dapat bersifat transparan pada intensitas rendah. Akan tetapi, pada intensitas yang sangat tinggi, absorpsi multifoton dan ionisasi medan kuat dapat menghasilkan elektron bebas. Elektron tersebut kemudian menyerap energi tambahan dan memicu ionisasi tumbukan berantai atau *avalanche ionization*. Oleh karena itu, material transparan juga dapat mengalami ablasi ketika intensitas laser melampaui ambang tertentu.

### b.2. Eksitasi dan termalisasi elektron

Setelah energi laser diserap, distribusi energi elektron berubah menjadi keadaan tidak setimbang. Sebagian elektron memiliki energi yang jauh lebih tinggi daripada elektron lain. Elektron-elektron berenergi tinggi kemudian mengalami tumbukan elektron-elektron sehingga energi tersebar di dalam subsistem elektronik. Proses ini disebut termalisasi elektron. Dalam logam, termalisasi elektron umumnya berlangsung pada skala waktu femtosecond hingga beberapa ratus femtosecond. Setelah termalisasi internal terjadi, subsistem elektron dapat didekati menggunakan distribusi Fermi-Dirac dengan temperatur elektron $T_e$. Namun, pada tahap ini temperatur elektron belum tentu sama dengan temperatur kisi atau ion $T_i$. Untuk pulsa ultrasingkat, keadaan yang terbentuk adalah

$$
T_e > T_i\,.
$$

Elektron dapat mencapai temperatur ribuan hingga puluhan ribu kelvin, sedangkan kisi masih berada mendekati temperatur awal. Kondisi tersebut disebut keadaan dua temperatur atau *two-temperature state*. Keadaan ini menjadi ciri penting interaksi laser ultrasingkat dengan logam.

Pada tahap dua temperatur, panas terutama dibawa oleh elektron. Konduktivitas termal logam dapat meningkat pada keadaan dua temperatur karena kapasitas panas elektron bertambah ketika degenerasi elektron berkurang. Energi yang mula-mula diserap pada lapisan optik yang tipis dapat dipindahkan oleh elektron ke bagian material yang lebih dalam sebelum keseimbangan elektron-ion tercapai. Akibatnya, ketebalan lapisan termal dapat mencapai beberapa kali ketebalan lapisan kulit optik.

### b.3. Transfer energi elektron-kisi

Elektron yang telah memperoleh energi dari laser selanjutnya berinteraksi dengan ion atau fonon penyusun kisi. Melalui interaksi elektron-fonon, energi elektron secara bertahap dipindahkan kepada kisi sehingga temperatur kisi meningkat. Waktu karakteristik proses ini disebut waktu relaksasi elektron-kisi atau waktu ekuilibrasi elektron-ion.

Untuk menggambarkan kondisi tersebut, digunakan **Two-Temperature Model**. Model ini memperlakukan elektron dan kisi sebagai dua subsistem yang mempunyai temperatur berbeda. Dalam bentuk sederhana, persamaan energi untuk subsistem elektron dan kisi dapat dituliskan sebagai

$$
C_e(T_e)\frac{\partial T_e}{\partial t} = \nabla \cdot (k_e \nabla T_e) - G(T_e - T_i) + S(z, t)\,,
$$

dan

$$
C_i(T_i)\frac{\partial T_i}{\partial t} = G(T_e - T_i)\,.
$$

Pada persamaan tersebut, $C_e$ adalah kapasitas panas elektron, $C_i$ adalah kapasitas panas kisi atau ion, $k_e$ adalah konduktivitas termal elektron, $G$ merupakan konstanta kopling elektron-kisi, dan $S(z, t)$ adalah sumber energi laser. Besaran $T_e$ dan $T_i$ masing-masing menunjukkan temperatur elektron dan temperatur kisi.

Suku $S(z, t)$ menggambarkan energi laser yang diserap sebagai fungsi posisi dan waktu. Suku

$$
G(T_e - T_i)
$$

menunjukkan laju perpindahan energi dari elektron kepada kisi. Jika $T_e$ jauh lebih tinggi daripada $T_i$, perpindahan energi berlangsung dengan cepat. Ketika kedua temperatur mendekati nilai yang sama, sistem berangsur-angsur memasuki keadaan satu temperatur.

Model dua temperatur pertama kali dikembangkan oleh Anisimov, Kapeliovich, dan Perelman pada tahun 1974. Model tersebut menjadi salah satu landasan utama untuk menjelaskan interaksi laser ultrasingkat dengan logam. Pengembangan berikutnya memasukkan konservasi massa, konservasi momentum, perubahan densitas, tekanan elektron, peleburan, dan perilaku elastoplastik material.

### b.4. Pembentukan lapisan panas

Energi yang diserap dan ditransfer di dalam target membentuk daerah panas di bawah permukaan. Daerah tersebut dapat didekati sebagai cakram tipis dengan radius lateral $R_L$ dan ketebalan termal $d_T$. Radius lateral terutama ditentukan oleh ukuran fokus laser, sedangkan ketebalan termal ditentukan oleh kedalaman absorpsi optik dan transport energi di dalam material.

Pada banyak eksperimen berlaku

$$
R_L \gg d_T\,.
$$

Oleh karena itu, pada tahap awal, aliran energi dan gerak material dapat didekati sebagai proses satu dimensi dalam arah tegak lurus permukaan. Untuk logam berkonduktivitas rendah yang disinari pulsa ultrasingkat, ketebalan lapisan panas dapat berada pada skala sekitar $10$ hingga beberapa puluh nanometer. Pada pulsa nanosecond, konduksi panas berlangsung lebih lama sehingga ketebalan lapisan panas dapat mencapai beberapa mikrometer, khususnya pada logam berkonduktivitas tinggi seperti emas, perak, tembaga, dan aluminium.

Untuk pendekatan difusi termal sederhana, panjang difusi panas dapat diperkirakan melalui

$$
L_{\mathrm{th}} \approx \sqrt{D\tau_L}\,,
$$

dengan $D$ merupakan difusivitas termal dan $\tau_L$ merupakan durasi pulsa. Persamaan tersebut menunjukkan bahwa semakin panjang durasi pulsa, semakin jauh energi termal dapat menyebar dari daerah absorpsi. Oleh karena itu, pulsa nanosecond umumnya menghasilkan daerah terpengaruh panas yang lebih besar dibandingkan pulsa femtosecond.

Pada pulsa ultrasingkat, pendekatan difusi klasik perlu digunakan secara hati-hati karena transport energi terutama berlangsung melalui subsistem elektron yang berada jauh dari kesetimbangan dengan kisi. Dalam keadaan dua temperatur, penyebaran energi oleh elektron dapat berlangsung dengan kecepatan efektif yang lebih tinggi daripada kecepatan suara. Pembentukan lapisan panas yang bersifat supersonik ini merupakan salah satu perbedaan mendasar antara ablasi pulsa ultrasingkat dan ablasi pulsa panjang.

### b.5 Pembentukan tekanan dan stress confinement

Pemanasan yang sangat cepat menyebabkan material berusaha memuai. Apabila pemanasan berlangsung lebih cepat daripada waktu yang dibutuhkan lapisan untuk mengembang, ekspansi termal tertahan dan tekanan tinggi terbentuk di dalam material. Waktu karakteristik respons mekanik tersebut adalah waktu akustik,

$$
t_s = \frac{d_T}{c_s}\,,
$$

dengan $d_T$ merupakan ketebalan lapisan panas dan $c_s$ merupakan kecepatan suara di dalam material.

Jika

$$
\tau_L \ll t_s\,,
$$

energi laser dimasukkan sebelum lapisan panas sempat mengembang secara mekanik. Kondisi tersebut dikenal sebagai *stress confinement*. Pada kondisi ini, densitas lapisan tidak banyak berubah selama pemanasan awal sehingga prosesnya mendekati kondisi isokhorik. Energi yang sangat besar pada volume yang hampir tetap menghasilkan peningkatan tekanan yang tinggi. Setelah pulsa berakhir atau setelah lapisan mulai memberikan respons mekanik, tekanan dilepaskan melalui gelombang kompresi dan gelombang rarefaksi. Gelombang kompresi bergerak menuju bagian dalam target, sedangkan gelombang yang bergerak menuju permukaan bebas dipantulkan sebagai gelombang tarik. Apabila tegangan tarik melampaui kekuatan tarik dinamis material, lapisan dapat mengalami kavitasi, pembentukan busa, dan spallation.

Apabila

$$
\tau_L \gg t_s\,,
$$

material telah mempunyai waktu untuk mengembang ketika laser masih memasok energi. Tekanan dapat dilepaskan secara bertahap sehingga nilai tekanan maksimum lebih rendah. Dalam rezim ini, mekanisme termal seperti peleburan dan evaporasi lebih dominan daripada pelepasan termomekanik.

### b.6. Ekspansi ablation plume

Material yang telah terlepas dari target membentuk ablation plume yang berkembang menjauhi permukaan. Plume dapat terdiri atas elektron, ion, atom netral, molekul, klaster, nanopartikel, droplet, dan fragmen padat. Temperatur, densitas, tekanan, dan kecepatan masing-masing komponen dapat berbeda.

Dalam vakum, plume mengalami ekspansi hampir bebas. Ekspansinya sangat cepat pada arah normal terhadap permukaan karena gradien tekanan terbesar berada pada arah tersebut. Distribusi sudut produk ablasi umumnya lebih sempit daripada distribusi isotropik. Karakter ini dimanfaatkan dalam Pulsed Laser Deposition karena plume dapat diarahkan menuju substrat.

Dalam gas, plume mengalami tumbukan dengan molekul medium. Tumbukan tersebut memperlambat ekspansi, meningkatkan kemungkinan reaksi kimia, dan dapat membentuk lapisan kejut. Pada tekanan gas yang lebih tinggi, plume dapat menjadi lebih terkurung sehingga densitas tumbukan meningkat dan pembentukan klaster menjadi lebih mudah.

Dalam cairan, ekspansi plume dibatasi dengan sangat kuat karena densitas dan impedansi akustik cairan jauh lebih besar daripada gas. Tekanan plume memampatkan cairan di sekitarnya dan menghasilkan gelombang kejut. Produk ablasi tertahan di dekat permukaan, mengalami pendinginan cepat, fragmentasi, nukleasi, dan kondensasi menjadi nanopartikel.

## c. Contoh Laser Ablation

Laser ablation dapat diterapkan pada berbagai kelompok material, mulai dari logam, semikonduktor, keramik, kaca, polimer, komposit, hingga jaringan biologis. Walaupun seluruh aplikasinya didasarkan pada pengkopelan energi laser dengan target, mekanisme pelepasan atau penghancuran material tidak selalu sama. Perbedaan sifat optik, elektronik, termal, dan mekanik menyebabkan setiap material memberikan respons yang berbeda terhadap panjang gelombang, intensitas, fluence, serta durasi pulsa yang digunakan.

Pada logam, energi laser terutama diserap oleh elektron konduksi, kemudian dipindahkan kepada kisi melalui interaksi elektron-fonon. Pada semikonduktor, energi laser dapat mengeksitasi elektron dari pita valensi menuju pita konduksi. Pada dielektrik transparan, ablasi umumnya terjadi melalui absorpsi nonlinier, ionisasi multifoton, atau ionisasi avalanche. Sementara itu, pada jaringan biologis, laser dapat menyebabkan pemanasan, koagulasi protein, penguapan air, fragmentasi fotomekanik, atau optical breakdown. Keragaman mekanisme tersebut menunjukkan bahwa laser ablation bukan sekadar proses penguapan, tetapi mencakup berbagai bentuk penghilangan, penghancuran, dan modifikasi material.

### c.1. Laser ablation pada tembaga

Tembaga merupakan salah satu logam yang sering digunakan sebagai material model dalam penelitian laser ablation. Logam ini mempunyai konduktivitas listrik dan termal yang tinggi serta reflektivitas yang relatif besar pada panjang gelombang cahaya tampak dan inframerah dekat. Akibatnya, sebagian energi laser yang datang dipantulkan, sedangkan sisanya diserap oleh elektron konduksi. Ketika energi yang diserap melampaui ambang ablasi, elektron mengalami peningkatan temperatur, kemudian mentransfer energi kepada kisi dan memicu peleburan, evaporasi, ionisasi, atau pelepasan mekanik.

Pada ablasi menggunakan pulsa nanosecond, durasi laser cukup panjang untuk memungkinkan transfer energi dari elektron kepada kisi berlangsung ketika pulsa masih diberikan. Energi juga mempunyai waktu untuk berdifusi ke bagian material yang lebih dalam, sehingga terbentuk lapisan cair yang relatif tebal. Sebagian cairan menguap, sedangkan sebagian lainnya terdorong ke luar oleh tekanan uap dan ekspansi plasma. Setelah pulsa berakhir, material cair yang tertinggal mengalami pembekuan kembali dan membentuk bibir kawah atau *recast rim*.

Pada pulsa femtosecond, energi laser diberikan jauh lebih cepat daripada waktu transfer energi elektron-kisi. Temperatur elektron dapat menjadi jauh lebih tinggi daripada temperatur kisi,

$$
T_e \gg T_i\,.
$$

Setelah itu, energi elektron ditransfer kepada kisi dalam rentang waktu picosecond. Pemanasan yang cepat dapat menghasilkan stress confinement, gelombang tekanan, kavitasi, serta spallation. Karena waktu yang tersedia bagi difusi panas sangat singkat, kawah yang dihasilkan biasanya mempunyai batas lebih tajam dan zona terpengaruh panas lebih kecil dibandingkan ablasi nanosecond.

Jika laser memiliki profil Gaussian, distribusi fluence pada permukaan tembaga dapat dinyatakan sebagai

$$
F(r) = F_0 \exp\left(-\frac{2r^2}{w_0^2}\right)\,,
$$

dengan $F_0$ merupakan fluence puncak, $r$ merupakan jarak dari pusat berkas, dan $w_0$ merupakan radius berkas. Ablasi hanya terjadi pada daerah yang memenuhi

$$
F(r) \ge F_{\mathrm{th}}\,.
$$

Hubungan antara diameter kawah $D$ dan fluence dapat dituliskan sebagai

$$
D^2 = 2w_0^2 \ln\left(\frac{F_0}{F_{\mathrm{th}}}\right)\,.
$$

Persamaan tersebut banyak digunakan untuk menentukan ambang ablasi secara eksperimental. Laser ablation pada tembaga digunakan dalam pembuatan jalur mikroelektronik, lubang mikro, perangkat mikrofluida, tekstur penyerap cahaya, dan nanopartikel tembaga.

### c.2. Laser ablation pada aluminium

Aluminium merupakan logam ringan dengan konduktivitas termal tinggi dan lapisan oksida alami pada permukaannya. Lapisan aluminium oksida mempunyai sifat optik dan termal yang berbeda dari aluminium di bawahnya. Keberadaan lapisan tersebut dapat memengaruhi absorpsi awal, nilai ambang ablasi, pembentukan plasma, serta bentuk kawah yang dihasilkan. Pada ablasi nanosecond, energi laser ditransfer ke dalam material melalui pemanasan dan konduksi termal. Lapisan cair yang terbentuk dapat terdorong menuju tepi kawah oleh recoil pressure. Setelah membeku kembali, cairan tersebut membentuk penumpukan material, droplet, serta permukaan yang relatif kasar. Ablasi dengan pulsa picosecond atau femtosecond mengurangi waktu difusi panas sehingga peleburan lateral dan pembentukan lapisan beku ulang dapat diperkecil.

Laser ablation pada aluminium digunakan untuk membuat lubang mikro, saluran pendingin, komponen elektronik, pola pada kemasan, serta tekstur permukaan. Struktur mikro dan nano yang dihasilkan dapat meningkatkan daya lekat suatu pelapis atau mengubah sifat pembasahan. Permukaan aluminium tertentu dapat berubah menjadi sangat hidrofilik segera setelah penyinaran, kemudian menjadi hidrofobik setelah berlangsungnya perubahan kimia dan adsorpsi senyawa dari lingkungan.

### c.3. Laser ablation pada emas dan produksi nanopartikel

Emas merupakan material penting dalam penelitian laser ablation karena mempunyai stabilitas kimia yang baik, konduktivitas elektron tinggi, serta respons plasmonik yang kuat pada ukuran nanometer. Emas sering digunakan sebagai target untuk mempelajari ablasi ultrasingkat dan sebagai bahan baku produksi nanopartikel untuk sensor, pencitraan biomedis, terapi fototermal, katalisis, serta perangkat optik. Pada penyinaran femtosecond, elektron dalam emas menyerap energi laser dan mencapai temperatur sangat tinggi sebelum kisi mengalami pemanasan yang berarti. Karena emas memiliki konduktivitas elektron tinggi, elektron panas dapat memindahkan energi melampaui kedalaman penetrasi optik awal. Ketebalan lapisan termal dapat mencapai sekitar $100$ hingga $150\ \mathrm{nm}$ pada kondisi tertentu. Dengan kecepatan suara sekitar $3{,}1\ \mathrm{km\,s^{-1}}$, waktu akustik lapisan tersebut berada pada orde beberapa puluh picosecond. Apabila durasi pulsa jauh lebih pendek daripada waktu akustik, energi dideposisikan dalam kondisi stress confinement sehingga terbentuk tekanan yang tinggi.

Ketika tekanan dilepaskan melalui gelombang rarefaksi, sebagian lapisan mengalami tegangan tarik. Jika tegangan tersebut melampaui kekuatan dinamis material, rongga-rongga terbentuk di dalam lapisan cair dan berkembang menjadi busa dua fase. Lapisan bagian atas dapat terlepas melalui spallation, sedangkan bagian lainnya kembali ke target dan mengalami pembekuan. Emas juga banyak digunakan dalam **Laser Ablation in Liquid**. Pada proses ini, target emas ditempatkan di dalam air, etanol, atau cairan lainnya, kemudian disinari menggunakan pulsa laser. Plume yang terbentuk tidak dapat mengembang secara bebas karena ditahan oleh cairan. Tekanan tinggi dan gelombang kejut terbentuk di sekitar permukaan, kemudian diikuti perkembangan gelembung kavitasi.

Material emas yang terablasi mengalami pendinginan, nukleasi, kondensasi, dan fragmentasi sehingga terbentuk nanopartikel di dalam cairan. Partikel berukuran kecil dapat terbentuk melalui kondensasi uap emas, sedangkan partikel yang lebih besar dapat berasal dari fragmentasi lapisan cair atau spallation shell. Oleh karena itu, distribusi ukuran nanopartikel sering menunjukkan lebih dari satu populasi. Nanopartikel emas mempunyai resonansi plasmon permukaan terlokalisasi atau *Localized Surface Plasmon Resonance*. Interaksi tersebut menyebabkan koloid nanopartikel emas memperlihatkan warna merah, ungu, atau kebiruan, bergantung pada ukuran, bentuk, konsentrasi, dan keadaan agregasinya. Keuntungan metode laser ablation dalam cairan adalah tidak diperlukannya prekursor kimia atau zat pereduksi, sehingga nanopartikel dapat mempunyai permukaan relatif bersih. Keterbatasannya meliputi distribusi ukuran yang cukup lebar, kemungkinan agregasi, perubahan kondisi fokus akibat gelembung, serta produktivitas yang masih perlu ditingkatkan.

### c.4. Laser ablation pada besi dan baja

Besi dan baja banyak diproses menggunakan laser ablation untuk pembersihan permukaan, penghilangan karat, pengupasan cat, pembuatan tekstur, pengeboran, serta pemotongan. Respons baja terhadap laser ditentukan oleh komposisi unsur paduan, struktur fase, ukuran butir, kondisi perlakuan panas, dan lapisan oksida permukaannya. Pada laser cleaning, energi laser dipilih agar lapisan kontaminan atau oksida mengalami ablasi tanpa merusak substrat. Proses selektif tersebut dapat tercapai apabila fluence memenuhi hubungan

$$
F_{\mathrm{th,lapisan}} < F < F_{\mathrm{th,substrat}}\,,
$$

dengan $F_{\mathrm{th,lapisan}}$ merupakan ambang ablasi lapisan pengotor dan $F_{\mathrm{th,substrat}}$ merupakan ambang ablasi material dasar. Fluence yang terlalu rendah menghasilkan pembersihan tidak sempurna, sedangkan fluence berlebihan dapat menyebabkan peleburan substrat, oksidasi, atau peningkatan kekasaran permukaan. Pulsa nanosecond cenderung menghasilkan peleburan dan oksidasi yang lebih nyata karena energi termal menyebar lebih jauh ke dalam material. Pulsa picosecond dan femtosecond dapat menghasilkan tekstur dengan zona termal lebih kecil. Struktur yang terbentuk dapat digunakan untuk mengatur koefisien gesek, retensi pelumas, daya lekat pelapis, ketahanan korosi, serta sifat pembasahan baja.

### c.5. Laser ablation pada silikon

Silikon merupakan semikonduktor utama dalam industri mikroelektronika dan fotovoltaik. Laser ablation pada silikon digunakan untuk membuat lubang mikro, saluran, struktur optik, sensor, perangkat mikroelektromekanik, serta permukaan penyerap untuk sel surya.Ketika energi foton mencukupi, elektron pada pita valensi dieksitasi menuju pita konduksi dan menghasilkan pasangan elektron-lubang. Pada intensitas tinggi, absorpsi multifoton dan ionisasi tumbukan dapat menghasilkan densitas pembawa muatan yang sangat besar. Pembawa muatan selanjutnya mentransfer energi kepada kisi sehingga silikon mengalami pemanasan, peleburan, evaporasi, atau fragmentasi.

Pada pulsa nanosecond, lapisan cair yang terbentuk relatif luas dan dapat mengalami pembekuan cepat. Resolidifikasi tersebut dapat menghasilkan cacat kristal, fase metastabil, serta tegangan sisa. Penggunaan pulsa femtosecond memperkecil difusi panas sehingga fitur yang dihasilkan mempunyai batas lebih tajam.Salah satu contoh penting ialah pembentukan **black silicon**. Penyinaran laser menghasilkan struktur mikro dan nano yang meningkatkan pemantulan berulang dan penjebakan cahaya. Akibatnya, reflektivitas permukaan menurun dan absorptansi meningkat. Black silicon digunakan dalam pengembangan sel surya, fotodetektor, dan sensor inframerah. Namun, proses laser juga dapat menghasilkan cacat rekombinasi, sehingga teksturisasi perlu diikuti pasivasi permukaan yang sesuai.

### c.6. Laser ablation pada kaca dan silika

Kaca berbasis silika merupakan material dielektrik dengan celah pita lebar. Pada intensitas rendah, kaca bersifat transparan terhadap banyak panjang gelombang cahaya tampak dan inframerah dekat. Pada intensitas sangat tinggi, khususnya menggunakan pulsa femtosecond, absorpsi nonlinier memungkinkan energi dideposisikan pada daerah fokus di dalam kaca.

Elektron bebas awal dapat dibentuk melalui absorpsi multifoton. Jika energi $n$ foton mencukupi untuk melampaui celah energi,

$$
nh\nu \ge E_g\,,
$$

elektron dapat berpindah menuju pita konduksi. Elektron tersebut menyerap energi tambahan dan menumbuk elektron lain sehingga terjadi ionisasi avalanche. Densitas elektron bebas yang tinggi menghasilkan plasma lokal, peningkatan tekanan, perubahan indeks bias, pembentukan rongga, retakan, atau ablasi.

Pulsa femtosecond memungkinkan pemrosesan bagian dalam material transparan. Berkas laser difokuskan pada kedalaman tertentu sehingga intensitas di titik fokus melampaui ambang modifikasi, sedangkan daerah sebelum fokus tetap relatif tidak berubah. Teknik ini digunakan untuk membuat waveguide optik, kanal mikrofluida tiga dimensi, kisi Bragg, memori optik, serta struktur fotonik terintegrasi. Jika fokus ditempatkan pada permukaan kaca, material dapat dikeluarkan melalui kombinasi ionisasi, ekspansi plasma, gelombang tekanan, dan fragmentasi. Fluence yang terlalu tinggi atau akumulasi energi yang berlebihan dapat menimbulkan retakan. Oleh karena itu, energi pulsa, aperture numerik, kecepatan pemindaian, serta jarak antarpulsa harus dikendalikan.

### c.7. Laser ablation untuk menghancurkan tumor

Dalam bidang onkologi, laser digunakan untuk menghancurkan atau mengurangi jaringan tumor secara lokal. Istilah "membersihkan tumor" dalam bahasa sehari-hari perlu dibedakan dari pengangkatan tumor secara mekanik. Pada laser ablation, jaringan tumor tidak selalu langsung dikeluarkan dari tubuh. Energi laser digunakan untuk menyebabkan kerusakan sel, koagulasi, atau nekrosis pada volume tumor yang ditargetkan. Salah satu metode yang digunakan adalah **Laser Interstitial Thermal Therapy** atau LITT. Pada prosedur tersebut, serat optik dimasukkan melalui kateter atau probe tipis menuju lokasi tumor dengan bantuan sistem pencitraan. Laser kemudian memanaskan ujung probe dan jaringan di sekelilingnya. National Cancer Institute mendefinisikan LITT sebagai terapi yang menggunakan panas dari berkas laser untuk menghancurkan jaringan abnormal, termasuk jaringan kanker. Teknik ini dapat digunakan untuk tumor otak tertentu, metastasis otak, dan radiation necrosis.

Mekanisme dasarnya dapat dinyatakan sebagai

energi laser $\rightarrow$ absorpsi jaringan $\rightarrow$ kenaikan temperatur $\rightarrow$ denaturasi protein

$\rightarrow$ nekrosis koagulatif. Air dan molekul lain di dalam jaringan menyerap energi laser dan mengubahnya menjadi panas. Peningkatan temperatur menyebabkan protein kehilangan struktur, membran sel rusak, mikrosirkulasi terganggu, dan sel tumor akhirnya mati. Jaringan yang telah mengalami nekrosis tetap berada di lokasi semula untuk sementara, kemudian secara bertahap mengalami perubahan dan dapat diserap oleh tubuh.

Distribusi temperatur di dalam jaringan dapat dijelaskan menggunakan persamaan bioheat Pennes,

$$
\rho c \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + Q_{\mathrm{laser}} + Q_{\mathrm{met}} - \rho_b c_b \omega_b (T - T_b)\,,
$$

dengan $\rho$ merupakan densitas jaringan, $c$ merupakan kapasitas panas, $k$ merupakan konduktivitas termal, $Q_{\mathrm{laser}}$ merupakan energi laser yang diserap, dan $\omega_b$ merupakan laju perfusi darah. Suku terakhir menjelaskan pengangkutan panas oleh aliran darah.

Pembuluh darah dapat membawa panas keluar dari daerah target dan menghasilkan **heat-sink** **effect**. Bagian tumor di dekat pembuluh darah besar mungkin menerima dosis termal lebih rendah daripada bagian lainnya. Kondisi tersebut dapat menghasilkan ablasi yang tidak lengkap apabila waktu dan daya laser tidak disesuaikan. Kerusakan jaringan ditentukan oleh temperatur dan lama pemanasan. Secara umum, jaringan yang dipertahankan pada temperatur sekitar $50$ hingga $60^{\circ}\mathrm{C}$ selama waktu tertentu dapat mengalami denaturasi protein dan kematian sel. Pada temperatur lebih tinggi, kerusakan berlangsung lebih cepat. Akan tetapi, temperatur mendekati atau melampaui $100^{\circ}\mathrm{C}$ dapat menyebabkan penguapan air, pembentukan gelembung, serta karbonisasi jaringan. Karbonisasi mengubah absorpsi optik dan dapat menyebabkan pemanasan menjadi lebih sulit dikendalikan.

Hubungan antara temperatur dan kerusakan biologis dapat didekati menggunakan model Arrhenius,

$$
\Omega(t) = \int_0^t A \exp\left(-\frac{E_a}{R T(\tau)}\right) d\tau\,,
$$

dengan $\Omega$ merupakan indeks kerusakan termal, $A$ merupakan faktor frekuensi, $E_a$ merupakan energi aktivasi kerusakan, $R$ merupakan konstanta gas universal, dan $T$ merupakan temperatur absolut. Model tersebut menunjukkan bahwa kerusakan termal bersifat kumulatif. Paparan singkat pada temperatur tinggi dapat menghasilkan efek serupa dengan paparan lebih lama pada temperatur yang lebih rendah.

Pada LITT untuk tumor otak, posisi probe ditentukan menggunakan pencitraan stereotaktik. Probe dimasukkan melalui lubang kecil pada tengkorak menuju target. MRI dapat digunakan untuk memantau perubahan temperatur selama prosedur melalui **MR thermometry**. Informasi tersebut membantu operator memperkirakan perkembangan zona ablasi dan menghentikan pemberian energi sebelum jaringan sehat di sekitar tumor menerima dosis termal yang berbahaya. Johns Hopkins Medicine menjelaskan bahwa LITT menggunakan probe berserat optik dan panduan MRI untuk menghancurkan jaringan abnormal secara minimal invasif.

Daerah di sekitar probe dapat dibagi menjadi zona sentral dengan temperatur tertinggi, zona koagulasi yang mengalami kematian sel permanen, zona transisi yang menerima pemanasan subletal, dan jaringan sehat yang harus dilindungi. Jika tumor mempunyai bentuk tidak beraturan, probe dapat dipindahkan ke beberapa posisi atau digunakan lebih dari satu lintasan agar seluruh volume sasaran memperoleh dosis termal yang memadai. Laser juga dapat digunakan melalui endoskop untuk menangani tumor pada saluran napas, saluran pencernaan, atau saluran kemih. Serat laser diarahkan ke jaringan tumor untuk memotong, menguapkan, atau mengkoagulasi jaringan. Pada kondisi tertentu, tujuannya adalah **debulking**, yaitu mengurangi volume tumor agar sumbatan, perdarahan, atau gejala lain dapat dikurangi. Prosedur tersebut tidak selalu dimaksudkan untuk menghilangkan seluruh sel kanker.

## d. Sifat-Sifat yang Dihasilkan oleh Laser Ablation

Laser ablation tidak hanya menyebabkan penghilangan massa dari permukaan material, tetapi juga menghasilkan perubahan sifat fisik, kimia, mekanik, optik, listrik, termal, dan biologis. Perubahan tersebut terjadi karena energi laser dideposisikan pada daerah yang sangat terlokalisasi dalam waktu singkat. Pemanasan cepat, perubahan fase, pembentukan plasma, gelombang tekanan, aliran material cair, pendinginan cepat, dan resolidifikasi menyebabkan struktur permukaan hasil ablasi berbeda dari material awal. Pada kondisi tertentu, perubahan yang dihasilkan hanya terdapat pada lapisan permukaan dengan ketebalan beberapa nanometer atau mikrometer, sedangkan sifat bagian dalam material tetap relatif tidak berubah.

Sifat akhir material ditentukan oleh kombinasi parameter laser, karakteristik target, dan kondisi lingkungan. Parameter laser yang berperan antara lain panjang gelombang, fluence, intensitas, durasi pulsa, laju pengulangan, jumlah pulsa, polarisasi, ukuran fokus, dan kecepatan pemindaian. Sifat target yang menentukan meliputi absorptivitas, reflektivitas, konduktivitas termal, kapasitas panas, temperatur lebur, kekuatan mekanik, struktur kristal, dan komposisi kimia. Selain itu, hasil ablasi juga dipengaruhi oleh lingkungan pemrosesan, seperti vakum, udara, gas reaktif, gas inert, dan cairan. Secara umum, perubahan yang dihasilkan oleh laser ablation dapat dibedakan menjadi perubahan morfologi, struktur mikro, komposisi kimia, sifat optik, sifat pembasahan, sifat mekanik, sifat listrik, sifat termal, dan sifat biologis. Masing-masing perubahan tersebut tidak selalu berdiri sendiri. Sebagai contoh, perubahan morfologi permukaan dapat mengubah reflektivitas, pembasahan, daya lekat, gesekan, dan respons biologis material secara bersamaan.

### d.1. Perubahan morfologi permukaan

Salah satu sifat yang paling mudah diamati setelah laser ablation adalah perubahan morfologi permukaan. Ketika fluence laser melampaui ambang ablasi, sebagian material terlepas dan meninggalkan kawah. Bentuk kawah ditentukan oleh distribusi energi pada berkas, mekanisme pelepasan material, sifat termal target, serta aliran lapisan cair selama dan setelah penyinaran. Untuk berkas Gaussian, fluence berubah terhadap jarak radial menurut persamaan

$$
F(r) = F_0 \exp\left(-\frac{2r^2}{w_0^2}\right)\,,
$$

dengan $F_0$ merupakan fluence maksimum pada pusat berkas, $r$ merupakan jarak dari pusat, dan $w_0$ merupakan radius berkas. Karena fluence tertinggi berada di pusat, kedalaman ablasi umumnya paling besar di dekat pusat berkas dan berkurang menuju tepi. Hal tersebut menghasilkan kawah dengan profil yang secara umum mengikuti distribusi energi laser.

Pada pulsa nanosecond, permukaan sering menunjukkan bibir kawah, droplet, percikan, dan lapisan yang mengalami pembekuan kembali. Morfologi tersebut terbentuk karena lapisan cair terdorong oleh recoil pressure serta ekspansi plasma. Material cair bergerak menuju tepi kawah dan membeku setelah pulsa berakhir. Akibatnya, permukaan dapat mempunyai kekasaran tinggi dan zona terpengaruh panas yang relatif luas.

Pada pulsa femtosecond, kedalaman difusi panas lebih kecil sehingga batas kawah dapat menjadi lebih tajam. Meskipun demikian, permukaan hasil ablasi ultrasingkat tidak selalu halus. Pada fluence tertentu dapat terbentuk nanopartikel, struktur berpori, fragmen hasil spallation, dan struktur periodik akibat interaksi berulang antara laser dan permukaan. Karena itu, istilah ablasi dingin tidak boleh diartikan bahwa tidak terdapat perubahan morfologi atau peleburan sama sekali.

Kekasaran permukaan biasanya dinyatakan melalui parameter seperti kekasaran rata-rata aritmetika,

$$
R_a = \frac{1}{L}\int_0^L |z(x)|\ dx\,,
$$

dengan $z(x)$ merupakan penyimpangan profil dari garis rata-rata sepanjang panjang evaluasi $L$. Parameter lain yang sering digunakan adalah $R_q$, yaitu akar kuadrat rata-rata penyimpangan tinggi,

$$
R_q = \sqrt{\frac{1}{L}\int_0^L z^2(x)\ dx}\,.
$$

Perubahan $R_a$ dan $R_q$ memengaruhi luas permukaan efektif, sifat adhesi, gesekan, pembasahan, serta hamburan cahaya. Namun, kekasaran satu dimensi tidak selalu cukup untuk mendeskripsikan struktur kompleks. Untuk tekstur laser yang bersifat tiga dimensi, parameter luas seperti $S_a$, distribusi tinggi, kerapatan puncak, dan dimensi fraktal dapat memberikan informasi yang lebih lengkap.

### d.2. Pembentukan struktur periodik permukaan

Penyinaran berulang dapat menghasilkan pola periodik yang dikenal sebagai Laser-Induced Periodic Surface Structures atau LIPSS. Struktur ini berbentuk garis-garis berulang dengan orientasi dan periode tertentu. Pembentukannya berkaitan dengan distribusi energi periodik di permukaan akibat interaksi antara gelombang laser datang, gelombang yang dihamburkan oleh kekasaran, dan eksitasi elektromagnetik permukaan. Distribusi energi tersebut menyebabkan peleburan, ablasi, dan perpindahan material secara tidak seragam.

LIPSS umumnya dibedakan menjadi dua kelompok utama, yaitu Low-Spatial-Frequency LIPSS dan High-Spatial-Frequency LIPSS. Struktur frekuensi spasial rendah mempunyai periode mendekati panjang gelombang laser, sedangkan struktur frekuensi spasial tinggi mempunyai periode yang jauh lebih kecil daripada panjang gelombang.

Secara umum, periode struktur dapat dinyatakan sebagai

$$
\Lambda = \frac{2\pi}{|k_{\mathrm{int}}|}\,,
$$

dengan $\Lambda$ merupakan periode struktur dan $k_{\mathrm{int}}$ merupakan vektor gelombang efektif yang berkaitan dengan pola interferensi di permukaan.

Orientasi pola dipengaruhi oleh polarisasi laser. Pada banyak logam, garis LIPSS terbentuk tegak lurus terhadap arah polarisasi medan listrik, meskipun orientasi sebenarnya bergantung pada material, fluence, jumlah pulsa, dan mekanisme eksitasi permukaan. Struktur LIPSS dapat digunakan untuk mengatur warna struktural, gesekan, daya lekat, pembasahan, respons sel, serta sifat optik permukaan.

### d.3. Perubahan struktur mikro dan kristalinitas

Laser ablation menghasilkan laju pemanasan dan pendinginan yang sangat tinggi. Kondisi tersebut dapat mengubah struktur kristal, ukuran butir, orientasi kristal, densitas cacat, serta distribusi fase material. Lapisan yang mengalami peleburan kemudian membeku kembali dalam waktu sangat singkat sehingga struktur akhirnya dapat berbeda dari struktur pada kondisi kesetimbangan. Jika kecepatan pendinginan tinggi, nukleasi kristal dapat berlangsung pada banyak lokasi, sedangkan waktu pertumbuhan butir sangat terbatas. Akibatnya, terbentuk struktur berbutir halus. Dalam kondisi tertentu, material cair dapat membeku tanpa sempat menyusun struktur kristal teratur sehingga terbentuk fase amorf atau semi-amorf.

Laju pendinginan secara sederhana dapat dinyatakan sebagai

$$
\dot{T} = \frac{dT}{dt}\,.
$$

Perubahan struktur kristal dianalisis melalui *X-ray Diffraction* atau XRD, difraksi elektron, mikroskop elektron transmisi, dan spektroskopi Raman. Pelebaran puncak XRD dapat memberikan informasi mengenai ukuran kristalit dan regangan mikro. Ukuran kristalit secara sederhana dapat diperkirakan menggunakan persamaan Scherrer,

$$
D = \frac{K\lambda_X}{\beta\cos\theta}\,,
$$

dengan $D$ merupakan ukuran kristalit, $K$ merupakan konstanta bentuk, $\lambda_X$ merupakan panjang gelombang sinar-X, $\beta$ merupakan lebar puncak difraksi, dan $\theta$ merupakan sudut Bragg.

Penggunaan persamaan Scherrer harus dilakukan secara hati-hati karena pelebaran puncak tidak hanya disebabkan oleh ukuran kristalit, tetapi juga oleh regangan, cacat, dan respons instrumen. Oleh karena itu, analisis struktur hasil laser ablation sebaiknya menggabungkan XRD dengan SEM, TEM, Raman, atau metode karakterisasi lainnya.

### d.4. Perubahan fase material

Energi laser dapat menyebabkan transformasi fase dari padat menjadi cair, cair menjadi uap, atau dari satu fase padat menuju fase padat lainnya. Fase baru dapat bertahan setelah material mendingin apabila proses pendinginannya terlalu cepat untuk mencapai keadaan kesetimbangan. Pada logam dan paduan, laser ablation dapat menghasilkan fase metastabil atau mengubah fraksi fase yang telah ada. Pada baja, misalnya, laju pemanasan dan pendinginan yang tinggi dapat mengubah distribusi ferit, perlit, austenit, atau martensit di sekitar zona termal, bergantung pada komposisi material dan siklus temperaturnya. Pada semikonduktor, peleburan dan resolidifikasi dapat menghasilkan lapisan amorf, polikristalin, atau kristal dengan densitas cacat yang berbeda.

Pada material oksida, tekanan oksigen di sekitar target dapat menentukan fase yang terbentuk. Ablasi dalam vakum dapat menyebabkan kehilangan oksigen, sedangkan ablasi dalam atmosfer oksigen dapat membantu mempertahankan atau meningkatkan stoikiometri oksida. Dalam PLD, tekanan dan komposisi gas latar menjadi parameter penting untuk menghasilkan film dengan fase yang dikehendaki. Transformasi fase dapat mengubah sifat material secara signifikan.

### d.5. Perubahan komposisi kimia permukaan

Selain mengubah struktur fisik, laser ablation dapat mengubah komposisi kimia permukaan. Perubahan tersebut terjadi melalui evaporasi selektif, oksidasi, reduksi, dekomposisi, reaksi dengan gas lingkungan, atau deposisi kembali produk ablasi. Pada material multikomponen, unsur dengan tekanan uap lebih tinggi dapat terlepas lebih mudah daripada unsur dengan tekanan uap lebih rendah. Akibatnya, komposisi permukaan setelah ablasi dapat berbeda dari komposisi awal. Fenomena ini dikenal sebagai preferential ablation atau ablasi preferensial. Jika proses dilakukan di udara, permukaan panas dan spesies reaktif dalam plasma dapat bereaksi dengan oksigen dan membentuk lapisan oksida. Pada aluminium dapat terbentuk atau berubah lapisan $\mathrm{Al_2O_3}$, sedangkan pada besi dapat terbentuk berbagai oksida seperti $\mathrm{FeO}$, $\mathrm{Fe_2O_3}$, dan $\mathrm{Fe_3O_4}$, bergantung pada temperatur dan ketersediaan oksigen.

Pemrosesan di dalam atmosfer nitrogen, amonia, oksigen, atau gas reaktif lain juga dapat menghasilkan nitridasi, oksidasi, atau pembentukan senyawa baru. Sebaliknya, penggunaan argon, helium, atau vakum dapat mengurangi reaksi kimia dengan lingkungan, meskipun tidak selalu menghilangkan seluruh kontaminasi karena target dan ruang proses masih dapat mengandung gas sisa. XPS terutama digunakan untuk menganalisis komposisi dan keadaan kimia beberapa nanometer teratas dari permukaan. EDS memberikan informasi unsur pada volume interaksi yang lebih besar. Oleh karena itu, hasil kedua metode dapat berbeda jika modifikasi kimia hanya terjadi pada lapisan yang sangat tipis.

### d.6. Perubahan sifat optik

Laser ablation dapat mengubah reflektivitas, absorptivitas, transmisivitas, indeks bias, warna, hamburan cahaya, dan respons plasmonik suatu material. Perubahan tersebut dapat berasal dari morfologi permukaan, komposisi kimia, struktur kristal, porositas, serta pembentukan struktur mikro dan nano. Untuk material yang tidak meneruskan cahaya secara signifikan, absorptivitas dapat diperkirakan sebagai

$$
A \approx 1 - R\,,
$$

dengan $A$ merupakan absorptivitas dan $R$ merupakan reflektivitas. Jika material juga meneruskan cahaya, hubungan lengkapnya menjadi

$$
A + R + T = 1\,.
$$

Permukaan yang sangat halus dapat memantulkan cahaya secara spekular. Setelah mengalami laser ablation, kekasaran meningkat dan cahaya dapat mengalami hamburan pada berbagai arah. Jika ukuran struktur sebanding dengan panjang gelombang, permukaan dapat memperlihatkan resonansi serta efek difraksi. Pada black silicon, struktur mikro-nano menyebabkan cahaya mengalami pemantulan berulang di antara kerucut atau pori. Sebagian besar energi akhirnya diserap sehingga reflektivitas menurun dan permukaan tampak hitam. Prinsip serupa diterapkan pada logam untuk menghasilkan black metal, yaitu permukaan logam dengan absorptansi tinggi pada rentang spektrum tertentu.

Pada struktur LIPSS, perubahan periodik dapat bertindak sebagai kisi difraksi. Cahaya putih yang datang dipisahkan menurut panjang gelombang sehingga permukaan memperlihatkan warna yang bergantung pada sudut pengamatan. Warna tersebut disebut warna struktural karena berasal dari geometri struktur, bukan semata-mata dari pigmen atau komposisi kimia. Hubungan kisi difraksi secara sederhana dapat dituliskan sebagai

$$
m\lambda = \Lambda(\sin\theta_m - \sin\theta_i)\,,
$$

dengan $m$ merupakan orde difraksi, $\lambda$ merupakan panjang gelombang, $\Lambda$ merupakan periode struktur, $\theta_i$ merupakan sudut datang, dan $\theta_m$ merupakan sudut difraksi. Dengan mengatur periode struktur melalui panjang gelombang, polarisasi, dan fluence laser, warna permukaan dapat direkayasa tanpa menambahkan bahan pewarna. Laser ablation juga menghasilkan nanopartikel logam yang mempunyai resonansi plasmon permukaan terlokalisasi. Pada nanopartikel emas, osilasi kolektif elektron konduksi menghasilkan pita absorpsi kuat pada spektrum tampak. Posisi dan lebar pita ditentukan oleh ukuran, bentuk, komposisi, medium, dan keadaan agregasi nanopartikel. Sifat tersebut digunakan dalam biosensor, pencitraan, fototermal, dan penguatan sinyal spektroskopi.

### d.7. Pembentukan nanopartikel dan perubahan sifatnya

Laser ablation dapat menghasilkan nanopartikel logam, semikonduktor, oksida, atau komposit. Nanopartikel dapat terbentuk dalam fase gas, vakum, atau cairan. Mekanismenya meliputi nukleasi dan kondensasi uap, pendinginan klaster, fragmentasi droplet, serta pecahnya spallation shell. Sifat nanopartikel berbeda dari material bulk karena besarnya rasio luas permukaan terhadap volume dan munculnya efek ukuran. Untuk partikel berbentuk bola dengan radius $r$, rasio luas permukaan terhadap volume adalah

$$
\frac{A}{V} = \frac{4\pi r^2}{\frac{4}{3}\pi r^3} = \frac{3}{r}\,.
$$

Persamaan tersebut menunjukkan bahwa ketika radius mengecil, fraksi atom yang berada di permukaan bertambah. Kondisi tersebut meningkatkan energi permukaan, aktivitas katalitik, reaktivitas kimia, dan interaksi dengan lingkungan.

Nanopartikel logam menunjukkan resonansi plasmonik, sedangkan nanopartikel semikonduktor dapat memperlihatkan *quantum confinement* jika dimensinya mendekati panjang karakteristik pembawa muatan. Nanopartikel magnetik dapat menunjukkan superparamagnetisme, sementara nanopartikel oksida dapat memiliki aktivitas fotokatalitik yang lebih tinggi daripada material bulk. Dalam laser ablation dalam cairan, nanopartikel yang baru terbentuk dapat mengalami pertumbuhan, agregasi, fragmentasi ulang, atau perubahan kimia. Jika pulsa berikutnya mengenai koloid yang telah terbentuk, partikel dapat menyerap kembali energi laser dan mengalami laser fragmentation. Proses tersebut dapat digunakan untuk memperkecil ukuran partikel, tetapi juga dapat mengubah distribusi bentuk dan komposisinya.

## e. Aplikasi Laser Ablation

Laser ablation telah berkembang menjadi teknologi penting dalam ilmu material, manufaktur, analisis kimia, energi, elektronika, kedokteran, dan lingkungan. Perkembangan tersebut didukung oleh kemampuan laser untuk mendeposisikan energi secara sangat terlokalisasi, tanpa kontak mekanik, serta dengan resolusi ruang dan waktu yang tinggi. Dengan mengatur panjang gelombang, durasi pulsa, fluence, laju pengulangan, dan ukuran fokus, laser ablation dapat digunakan untuk menghilangkan material, membentuk struktur mikro dan nano, menyintesis nanopartikel, mendeposisikan film tipis, menganalisis komposisi unsur, atau menghancurkan jaringan biologis secara selektif.

Aplikasi laser ablation tidak hanya ditentukan oleh kemampuan laser menghasilkan fluence tinggi. Keberhasilan setiap proses bergantung pada hubungan antara parameter laser, sifat material target, dan kondisi lingkungan. Laser nanosecond, misalnya, sering dipilih untuk aplikasi yang memerlukan produktivitas tinggi dan biaya sistem yang lebih rendah. Laser picosecond dan femtosecond digunakan ketika diperlukan ketelitian tinggi, zona terpengaruh panas yang kecil, atau pemrosesan material transparan melalui absorpsi nonlinier. Lingkungan vakum banyak digunakan dalam deposisi film tipis, sedangkan medium cair digunakan dalam produksi nanopartikel dan beberapa proses biomedis.

### e.1. Mikrofabrikasi dan nanofabrikasi

Salah satu aplikasi utama laser ablation adalah pembuatan struktur dengan ukuran mikrometer hingga nanometer. Berkas laser difokuskan pada permukaan target, kemudian digerakkan mengikuti lintasan tertentu untuk membentuk lubang, alur, kanal, rongga, dan pola kompleks. Karena prosesnya tidak menggunakan alat potong yang bersentuhan langsung dengan material, tidak terjadi keausan mekanik seperti pada proses frais, bubut, atau pengeboran konvensional. Resolusi lateral pemrosesan secara umum dipengaruhi oleh panjang gelombang laser dan aperture numerik sistem pemfokusan. Ukuran titik fokus yang dibatasi difraksi dapat diperkirakan melalui

$$
d \approx \frac{1{,}22\lambda}{2NA}\,,
$$

dengan $d$ merupakan diameter titik fokus, $\lambda$ merupakan panjang gelombang, dan $NA$ merupakan aperture numerik lensa. Persamaan tersebut menunjukkan bahwa panjang gelombang lebih pendek dan aperture numerik lebih besar menghasilkan fokus yang lebih kecil.

Dalam laser ablation, ukuran fitur dapat lebih kecil daripada diameter fokus optik karena hanya bagian berkas yang fluence-nya melampaui ambang ablasi yang menghilangkan material. Untuk distribusi Gaussian,

$$
F(r) = F_0\exp\left(-\frac{2r^2}{w_0^2}\right)\,.
$$

Jika fluence puncak sedikit berada di atas ambang, hanya daerah sempit di pusat berkas yang mengalami ablasi. Kondisi tersebut memungkinkan pembentukan fitur yang ukurannya lebih kecil daripada diameter penuh berkas.

Mikrofabrikasi menggunakan laser ablation dimanfaatkan untuk membuat:

- lubang mikro pada logam, keramik, dan polimer;
- kanal mikrofluida;
- nozzle berdiameter kecil;
- filter dan membran;
- struktur pada perangkat mikroelektromekanik;
- rongga optik;
- serta pola konduktif pada perangkat elektronika.

Pulsa femtosecond lebih sesuai untuk fitur presisi karena energi dideposisikan sebelum panas menyebar secara luas. Namun, produktivitasnya dapat lebih rendah dan biaya peralatannya lebih tinggi dibandingkan sistem nanosecond. Untuk produksi industri, parameter laser harus diseimbangkan antara ketelitian, kualitas permukaan, laju penghilangan material, dan biaya operasi.

### e.2. Pengeboran, pemotongan, dan pembuatan alur

Laser ablation digunakan untuk membuat lubang atau potongan pada material yang sulit diproses secara mekanik, termasuk paduan temperatur tinggi, keramik, kaca, komposit, dan material berlapis. Pada pengeboran laser, sejumlah pulsa diarahkan ke satu lokasi sehingga material secara bertahap dikeluarkan dan membentuk lubang.

Kedalaman ablasi per pulsa pada beberapa kondisi dapat didekati menggunakan

$$
d = \delta_{\mathrm{eff}}\ln\left(\frac{F}{F_{\mathrm{th}}}\right)\,,
$$

dengan $d$ merupakan kedalaman ablasi, $\delta_{\mathrm{eff}}$ merupakan kedalaman deposisi energi efektif, $F$ merupakan fluence, dan $F_{\mathrm{th}}$ merupakan fluence ambang. Jika jumlah pulsa adalah $N$, kedalaman total secara sederhana dapat diperkirakan sebagai

$$
D \approx Nd\,.
$$

Hubungan tersebut hanya berlaku sebagai pendekatan awal. Pada lubang yang semakin dalam, geometri dinding dapat menyebabkan refleksi berulang, perubahan fokus, penyerapan plume, dan kesulitan mengeluarkan material. Karena itu, kedalaman tidak selalu bertambah secara linear terhadap jumlah pulsa. Pengeboran laser digunakan untuk membuat lubang pendingin pada sudu turbin, nozzle injektor, filter presisi, komponen medis, dan papan sirkuit. Pada suhu turbin gas, lubang pendingin biasanya mempunyai geometri tertentu agar udara membentuk lapisan protektif di atas permukaan.

Kualitas lubang harus dievaluasi berdasarkan diameter masuk dan keluar, ketirusan, lapisan beku ulang, retakan mikro, dan zona terpengaruh panas. Pada pemotongan laser, berkas digerakkan mengikuti kontur yang dikehendaki. Material dapat dikeluarkan melalui evaporasi, peleburan yang dibantu gas, atau ablasi ultracepat. Pemotongan dengan pulsa ultrasingkat digunakan ketika diperlukan kerf sempit dan kerusakan termal kecil, seperti pada kaca tipis, wafer semikonduktor, stent medis, dan komponen mikroelektronika.

### e.3. Laser cleaning

Laser cleaning merupakan proses penghilangan karat, cat, oksida, minyak, debu, residu organik, atau kontaminan menggunakan laser. Prinsip utamanya adalah perbedaan absorpsi dan ambang ablasi antara lapisan kontaminan dan substrat.

Proses selektif dapat berlangsung jika

$$
F_{\mathrm{th,lapisan}} < F < F_{\mathrm{th,substrat}}\,.
$$

Dalam rentang tersebut, lapisan pengotor mengalami ablasi, sedangkan material dasar tetap relatif utuh. Mekanisme pembersihan dapat melibatkan evaporasi, fragmentasi, ekspansi termal cepat, gelombang tekanan, dan pelepasan lapisan akibat perbedaan koefisien ekspansi termal. Dibandingkan sandblasting dan pembersihan kimia, laser cleaning tidak memerlukan media abrasif dalam jumlah besar dan dapat dikendalikan secara lokal. Namun, plume dan debu hasil pembersihan harus dikumpulkan menggunakan sistem ekstraksi. Kesalahan pemilihan fluence dapat melelehkan substrat, mengubah warna, menghasilkan oksida baru, atau merusak detail permukaan.

### e.4. Penandaan dan pengukiran laser

Laser ablation digunakan untuk membuat tanda permanen pada logam, polimer, keramik, kaca, dan komposit. Informasi yang dibuat dapat berupa teks, nomor seri, kode batang, QR code, logo, atau pola keamanan. Keunggulannya adalah tidak memerlukan tinta, dapat diotomatisasi, mempunyai resolusi tinggi, dan sulit dihapus tanpa meninggalkan bekas. Aplikasinya meliputi keterlacakan komponen otomotif dan penerbangan, identifikasi instrumen medis, kemasan elektronik, perangkat konsumen, dan dokumen keamanan. Pada komponen kritis, kedalaman tanda harus dikendalikan agar tidak menjadi sumber konsentrasi tegangan atau retak lelah. Oleh karena itu, penandaan komponen penerbangan dan medis memerlukan prosedur validasi yang lebih ketat dibandingkan penandaan dekoratif.

### e.5. Aplikasi dalam industri semikonduktor dan elektronika

Dalam industri elektronika, laser ablation digunakan untuk memotong wafer, membuat via, menghilangkan lapisan tipis, membentuk jalur, memperbaiki sirkuit, dan memproses kemasan. Presisi tinggi diperlukan karena perangkat memiliki dimensi kecil dan terdiri atas banyak lapisan dengan sifat optik serta termal berbeda.

Pada *laser scribing*, laser membuat alur untuk memisahkan atau mengisolasi bagian perangkat. Teknik ini digunakan pada sel surya film tipis, panel display, dan perangkat elektronik fleksibel. Laser dapat dipilih agar lapisan tertentu terablasi tanpa merusak lapisan di bawahnya.

Selektivitas dapat diperoleh jika ambang ablasi lapisan sasaran lebih rendah daripada ambang substrat,

$$
F_{\mathrm{th,target}} < F < F_{\mathrm{th,substrat}}\,.
$$

Pada produksi papan sirkuit, laser digunakan untuk membuat microvia yang menghubungkan lapisan konduktif. Laser ultraviolet memberikan fokus kecil dan absorpsi yang baik pada banyak polimer, sedangkan laser ultrasingkat digunakan untuk mengurangi karbonisasi serta kerusakan termal.

Laser ablation juga digunakan dalam *circuit trimming*. Sebagian resistor film tipis dihilangkan secara terkendali untuk menyesuaikan nilai resistansinya. Proses dihentikan ketika nilai listrik mencapai toleransi yang ditentukan.

### e.6. Aplikasi dalam energi

Laser ablation digunakan dalam pembuatan dan modifikasi material untuk sel surya, baterai, sel bahan bakar, dan sistem konversi energi. Pada sel surya silikon, teksturisasi mengurangi reflektivitas dan meningkatkan panjang lintasan optik cahaya. Laser juga digunakan untuk membuat kontak, mengisolasi tepi, membuka lapisan pasivasi secara lokal, dan memisahkan sel. Pada baterai, laser dapat membentuk pori dan saluran pada elektroda. Struktur tersebut memperpendek lintasan difusi ion dan meningkatkan luas antarmuka antara elektroda dan elektrolit. Namun, penghilangan material berlebihan dapat mengurangi densitas energi dan melemahkan elektroda.

Pada elektroliser dan sel bahan bakar, laser ablation digunakan untuk membentuk tekstur serta meningkatkan luas permukaan katalis. Nanopartikel yang dihasilkan melalui ablasi juga dapat digunakan sebagai katalis karena memiliki rasio luas permukaan terhadap volume yang tinggi. Dalam sistem energi surya termal, laser dapat menghasilkan permukaan penyerap dengan reflektivitas rendah. Permukaan harus memiliki absorptansi tinggi pada spektrum matahari, tetapi idealnya tidak mempunyai emisivitas inframerah yang terlalu tinggi agar kehilangan panas tetap kecil. Karena itu, evaluasi tidak cukup hanya berdasarkan warna hitam secara visual.

### e.7. Ablasi tumor dengan LITT

Dalam onkologi, laser dapat digunakan untuk menghancurkan tumor secara lokal melalui Laser Interstitial Thermal Therapy. Serat optik dimasukkan melalui probe menuju jaringan tumor menggunakan panduan pencitraan. Energi laser diserap oleh jaringan dan dikonversi menjadi panas. Peningkatan temperatur menyebabkan denaturasi protein, kerusakan membran, trombosis mikrovaskular, dan nekrosis koagulatif. LITT merupakan prosedur invasif minimal, tetapi bukan tindakan tanpa risiko. Probe tetap harus melewati jaringan, sedangkan panas dapat menyebar keluar dari tumor. Risiko prosedur meliputi perdarahan, infeksi, edema, cedera termal, gangguan neurologis, dan ablasi tidak lengkap.

Dibandingkan operasi konvensional, LITT menggunakan akses yang lebih kecil dan pada pasien terpilih dapat menghasilkan masa pemulihan lebih singkat. Akan tetapi, jaringan tumor yang rusak tidak langsung dikeluarkan dari tubuh. Hal tersebut berbeda dari operasi terbuka yang mengangkat massa tumor secara mekanik. Johns Hopkins Medicine menjelaskan bahwa LITT menggunakan probe berserat optik dan panduan MRI, serta dapat memberikan luka lebih kecil dan pemulihan lebih cepat dibandingkan kraniotomi pada pasien yang sesuai.

LITT lebih mungkin dipertimbangkan untuk lesi terlokalisasi yang dapat dicakup oleh zona pemanasan. Tumor besar, tumor berbentuk tidak beraturan, atau tumor yang menimbulkan tekanan berat mungkin lebih memerlukan operasi konvensional. Pemilihan metode dilakukan berdasarkan ukuran, lokasi, tipe tumor, hubungan dengan saraf dan pembuluh darah, kondisi pasien, serta terapi sebelumnya. LITT merupakan pilihan untuk kondisi tertentu, bukan pengganti seluruh operasi tumor.

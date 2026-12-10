---
title: "Sputtering: Dari Analogi Biliar Atomik hingga Persamaan Schrödinger"
description: "Versi panjang dari presentasi kelompokku di FI5131 tentang sputtering. Pengantar tanpa rumus dulu, lalu semua persamaannya diturunkan satu per satu lengkap dengan referensinya."
date: 2026-12-02
lang: id
tags:
  - research-notes
  - material-elektronik
  - fisika-semikonduktor
  - sputtering
  - thin-film
  - fi5131
  - fi5131-classwork
  - author/20226017
authors:
  - name: "Mirza Hidayat"
    nim: "20226017"
    program: "Magister Fisika"
course: "FI5131 Material Elektronik"
lecturer: "Prof. Dr. Eng. Mikrajuddin Abdullah, M.Si."
year: 2026
chapter: pvd
section: Sputtering
order: 1
conversion: authored
aliases:
  - "../../../FI5131-Sputtering/Sputtering---Dari-Analogi-Biliar-Atomik-hingga-Persamaan-Schrödinger"
draft: false
body_sha256: "4ef109e77d7c133977eb28da016fbf599c1d161656742b08bb10858aff48f016"
publish: true
---

> _awalnya ini presentasi kelompok 8–10 menit buat kelas FI5131 Material Elektronik. sepuluh menit ternyata nggak cukup, jadi ini versi panjangnya._

> [!info] Read in English
> Tulisan ini juga tersedia dalam bahasa Inggris: [[Sputtering - From Atomic Billiards to the Schrödinger Equation|English version]].

Halo kawan-kawan,

Coba lihat HP kamu sekarang dan miringkan layarnya ke arah lampu sebentar.

Kaca yang kamu sentuh itu transparan, tapi sekaligus bisa menghantarkan listrik. Di atasnya ada lapisan tipis indium tin oxide (ITO). Di dalam chip di bawahnya, kabel tembaga dipisahkan dari silikon oleh dinding penghalang setebal kira-kira 15 atom. Di MRAM (jenis memori magnetik yang lebih baru), elektron melewati dinding oksida setebal sekitar 5 atom dengan cara menerobosnya (*tunnelling*).

Dari semua ini, mungkin sempat terpikir bagaimana kita bisa menaruh lapisan setebal hanya beberapa puluh atom secara rata di seluruh permukaan sebuah wafer (lempengan tipis semikonduktor, biasanya silikon, tempat chip dibuat). Hal pertama yang kepikiran biasanya melelehkan bahan lalu melapiskannya, seperti membuat kaca. Masalahnya, bagaimana caranya melelehkan dan meratakan lapisan sekecil beberapa atom? Metode modern yang paling banyak dipakai industri tidak perlu melelehkan apa pun. Atom-atomnya dicungkil keluar dari balok padat, satu tumbukan demi satu tumbukan. Itulah **sputtering** (Ohring, 2002; Mattox, 2010).

> [!summary] Versi singkatnya (belum pakai rumus)
> Tembakkan ion argon ke pelat padat dari bahan yang mau dilapiskan (**target**). Ion menghantam permukaannya seperti bola putih saat *break* di biliar, dan beberapa atom di permukaan terlepas. Atom-atom itu terbang melintasi ruang yang hampir vakum, lalu menempel di benda yang mau dilapisi (**substrat**), membangun lapisan tipis atom demi atom.

Tulisan ini kubagi dua. Bagian I bisa dibaca siapa saja tanpa latar belakang fisika. Bagian II mengikuti alur presentasiku dan menurunkan setiap persamaan dari awal, lengkap dengan arti fisis di tiap langkahnya. Langsung loncat saja ke bagian yang kamu cari.

---

# Bagian I: Gambaran Intuitifnya

## 1. Kenapa nggak dididihkan aja logamnya?

Ini juga pikiran pertamaku: panaskan logamnya di ruang vakum sampai menguap, lalu biarkan uapnya mengembun di kaca, mirip uap air yang bikin cermin kamar mandi berembun. Metode itu memang ada (**evaporasi termal**) dan banyak dipakai, tapi untuk elektronik ada tiga masalah besar (Ohring, 2002):

1. Ada logam yang praktis nggak bisa dididihkan. Tungsten ($\text{W}$), yang dipakai di mana-mana di chip modern, baru *meleleh* di $3.422\,{}^\circ\text{C}$, lebih dari separuh suhu permukaan Matahari.
2. Paduan kehilangan resepnya. Mirip anggur yang dipanaskan di mana alkohol menguap duluan, pada paduan logam unsur yang tekanan uapnya lebih tinggi akan kabur duluan. Komposisi lapisannya jadi beda dari bahan awalnya.
3. Atom hasil evaporasi mendarat terlalu pelan. Energinya cuma sekitar $0{,}2\text{ eV}$, jatuh lembut kayak salju, sehingga lapisannya punya celah mikro dan daya lekatnya lebih lemah.

Sputtering menghindari ketiganya. Kalau memanaskan atom keluar itu sumber masalahnya, ya pukul saja keluar secara mekanik.


![[fig01_taxonomy.png]]
*Posisi sputtering di antara metode deposisi lapisan tipis.*

## 2. Di dalam ruang sputtering (dan apa itu target)

Di dalam mesin sputtering, komponen utamanya adalah **target**: sebuah pelat padat dari bahan yang ingin kita jadikan lapisan tipis (misalnya tembaga, titanium, atau oksida). Pelat target ini dipasang sebagai elektroda negatif (**katoda**) dan selalu dialiri air pendingin di bagian belakangnya. Di seberangnya, berjarak $5\text{–}10\text{ cm}$, diletakkan **substrat** (wafer silikon, kaca, atau mata bor yang mau dilapisi).

Pertama, pompa vakum menurunkan tekanan ruang baja sampai sekitar $10^{-5}\text{ Pa}$ (kira-kira sepersepuluh miliar tekanan atmosfer) supaya uap air dan oksigen pengotor hilang. Setelah bersih, sedikit gas **argon** dimasukkan pada tekanan kerja $0{,}1\text{–}1\text{ Pa}$, lalu pelat target diberi tegangan negatif antara $-300$ sampai $-600\text{ V}$. Itu rentang kerja magnetron industri: cukup untuk menyalakan plasma dan melontarkan atom, tapi belum sampai sebagian besar dayanya habis jadi panas di target (Ohring, 2002; Kelly & Arnell, 2000). Di tulisan ini aku pakai $-450\text{ V}$ sebagai angka tengahnya.

Begitu tegangan menyala, muncul cahaya ungu kebiruan: **plasma**. Ion argon bermuatan positif ($\text{Ar}^+$) tertarik melaju ke target yang negatif, menghantamnya, dan melontarkan atom target yang netral melintasi ruang menuju substrat.

Kenapa argon, bukan gas lain? Argon itu gas mulia, jadi tidak bereaksi dengan target atau mengotori film. Massanya ($40\text{ u}$) dekat dengan logam yang paling sering dilapiskan ($\text{Al}$ 27, $\text{Ti}$ 48, $\text{Cu}$ 64), sedangkan helium ($4\text{ u}$) kelewat ringan, seperti bola pingpong menabrak bola bowling. Dan argon murah: $0{,}93\%$ udara yang kita hirup adalah argon (Ohring, 2002). Di bagian 4 nanti hitungan tumbukannya menunjukkan kenapa massa itu penting.


![[fig02_chamber.png]]
*Bagian dalam ruang sputtering: plasma Ar di antara target negatif dan substrat.*

---

Itu tadi seluruh idenya tanpa rumus. Mulai dari sini aku ikuti alur presentasinya dan menurunkan setiap persamaan dari awal, sambil menjelaskan tiap simbol begitu muncul. (bagian ini yang paling lama aku pahami, jadi sabar ya)

---

# Bagian II: Fisikanya, Langkah demi Langkah

## 3. Lucutan pijar dan selubung katoda

Setiap gas selalu punya segelintir elektron bebas yang nyasar, misalnya dari sinar kosmik. Begitu medan listrik mempercepat satu elektron melewati energi ionisasi argon ($E_i = 15{,}76\text{ eV}$), elektron itu bisa menabrak atom argon dan melepaskan elektron kedua:

$$
\text{Ar} + e^- \longrightarrow \text{Ar}^+ + 2e^-
$$

Sekarang ada dua elektron, dua-duanya dipercepat lagi, dan jadinya efek bola salju: **longsoran** (*avalanche*). Waktu ion $\text{Ar}^+$ menghantam pelat target yang negatif, ion itu juga melepaskan elektron sekunder (sekitar $\gamma_{se} \approx 0{,}1$ elektron per ion), dan elektron-elektron inilah yang menjaga lucutan pijar (*glow discharge*) tetap menyala sendiri (Chapman, 1980; Ohring, 2002). Proses ini hanya jalan di rentang tertentu dari tekanan kali jarak elektroda, $p \cdot d$, yang dikenal sebagai **hukum Paschen** (Chapman, 1980): kalau terlalu rendah, elektron lewat tanpa sempat menabrak atom argon; kalau terlalu tinggi, elektron keburu bertabrakan sebelum sempat mengumpulkan energi $15{,}76\text{ eV}$.

Nah, ini pertanyaan yang sempat bikin aku bingung waktu membaca literaturnya: target dipasang di $-450\text{ V}$, sedangkan dinding ruang di-*ground* di $0\text{ V}$. Tegangannya sebenarnya jatuh di mana?

Ternyata tidak merata di sepanjang ruang. Bagian tengah plasma penuh dengan elektron bebas yang sangat lincah, sehingga plasma menghantarkan listrik dengan baik dan medan listrik di dalamnya hampir nol ($E \approx 0$). Potensial plasma duduk hampir datar di nilai positif kecil, $V_p \approx +5\text{–}10\text{ V}$. Akibatnya hampir seluruh beda potensial jatuh di lapisan gelap tipis tepat di depan target, tebalnya cuma $d_s \approx 2\text{–}5\text{ mm}$. Lapisan inilah **selubung katoda** (*cathode sheath* atau *dark space*) (Chapman, 1980; Ohring, 2002).

Tiga hukum dasar menentukan bentuk kurva potensial $V(x)$ di dalamnya, dengan asumsi ion tidak bertumbukan selama melintas:
1. **Kekekalan energi ion** (muatan $+e$, massa $M_1$): $\frac{1}{2}M_1 v_i^2 = e(V_p - V(x))$, jadi $v_i(x) \propto (V_p - V)^{1/2}$.
2. **Kontinuitas arus.** Rapat arus ion $J_i = e n_i(x) v_i(x)$ sama di tiap irisan, jadi makin cepat ionnya, makin tipis rapatnya: $n_i(x) = \frac{J_i}{e v_i(x)} \propto (V_p - V)^{-1/2}$.
3. **Persamaan Poisson** untuk lapisan muatan ruang positif ini (target negatif menolak elektron menjauh, jadi yang tersisa cuma ion):

$$
\frac{d^2 V}{dx^2} = -\frac{e\,n_i(x)}{\varepsilon_0} \propto -(V_p - V)^{-1/2}
$$

Integralkan dua kali dengan syarat batas $V(0) = V_d$ di permukaan target dan medan nol di tepi plasma $x = d_s$, hasilnya adalah **hukum Child–Langmuir** (Chapman, 1980; Mattox, 2010):

$$
J_i = \frac{4\varepsilon_0}{9}\sqrt{\frac{2e}{M_1}}\,\frac{(V_p - V_d)^{3/2}}{d_s^2}, \qquad V(x) = V_p - (V_p - V_d)\left(1 - \frac{x}{d_s}\right)^{4/3}
$$

Secara fisis, selubung katoda bekerja seperti ketapel elektrostatik. Setiap ion $\text{Ar}^+$ yang hanyut keluar dari plasma masuk ke selubung langsung dipercepat lurus menghantam target, dan tiba dengan energi

$$
E_{\text{ion}} \approx e\bigl(|V_d| + V_p\bigr)
$$

Jadi memutar catu daya ke $-450\text{ V}$ langsung menetapkan seberapa keras ion menghantam permukaan target: sekitar $450\text{ eV}$.


![[fig03_sheath.png]]
*Selubung katoda: hampir seluruh tegangan jatuh di beberapa milimeter dekat target.*

---

## 4. Tumbukan elastis: menurunkan faktor kecocokan massa $\gamma$

Barusan kita melihat bagaimana selubung katoda melontarkan ion $\text{Ar}^+$ lurus menghantam permukaan target dengan energi sekitar $450\text{ eV}$. Pertanyaan berikutnya: **begitu ion ini menabrak salah satu atom target, berapa persen dari $450\text{ eV}$ itu yang benar-benar berpindah ke atom target?**

Di sinilah analogi biliar tadi jadi konkret. Kalau bola putih menabrak bola biliar lain yang sama beratnya lurus di tengah, bola putih berhenti total dan seluruh energinya pindah ke bola kedua. Sebaliknya, kalau bola pingpong menabrak bola bowling, bola pingpong cuma memantul balik dan bola bowling hampir tidak bergeming. Mari kita hitung angka persisnya.

Ambil ion bermassa $M_1$, kecepatan awal $v_1$, dan energi kinetik $E = \frac{1}{2}M_1 v_1^2$. Ion ini menabrak atom target bermassa $M_2$ yang mula-mula diam ($v_2 = 0$), lurus berhadapan (*head-on elastic collision*). Sebut kecepatan keduanya setelah tumbukan $v_1'$ dan $v_2'$.

Kita mulai dari dua hukum kekekalan mekanika klasik, **momentum** dan **energi kinetik** (Ohring, 2002):

$$
M_1 v_1 = M_1 v_1' + M_2 v_2' \tag{1}
$$

$$
\frac{1}{2}M_1 v_1^2 = \frac{1}{2}M_1 v_1'^2 + \frac{1}{2}M_2 v_2'^2 \tag{2}
$$

Aljabarnya satu langkah demi satu langkah:
- Pindahkan semua suku $M_1$ ke kiri:
  $$
  M_1(v_1 - v_1') = M_2 v_2' \tag{1a}
  $$
  $$
  M_1(v_1^2 - v_1'^2) = M_2 v_2'^2 \implies M_1(v_1 - v_1')(v_1 + v_1') = M_2 v_2'^2 \tag{2a}
  $$
- Kenapa $(v_1^2 - v_1'^2)$ difaktorkan? Supaya waktu (2a) dibagi (1a), suku $M_1(v_1 - v_1')$ langsung hilang sekaligus dan persamaan kuadrat berubah jadi linear:
  $$
  v_1 + v_1' = v_2' \implies v_1' = v_2' - v_1
  $$
- Masukkan $v_1'$ kembali ke (1) untuk mencari kecepatan atom target $v_2'$:
  $$
  M_1 v_1 = M_1(v_2' - v_1) + M_2 v_2' \implies 2 M_1 v_1 = (M_1 + M_2)v_2' \implies v_2' = \frac{2 M_1}{M_1 + M_2}\,v_1
  $$

Sekarang masukkan $v_2'$ ke energi kinetik maksimum yang diterima atom target, $T_{\max} = \frac{1}{2}M_2 v_2'^2$:

$$
T_{\max} = \frac{1}{2}M_2 \left(\frac{2 M_1}{M_1 + M_2}\right)^2 v_1^2 = \frac{4 M_1 M_2}{(M_1 + M_2)^2}\left(\frac{1}{2}M_1 v_1^2\right)
$$

Karena $E = \frac{1}{2}M_1 v_1^2$, kita dapat **faktor transfer energi $\gamma$**:

$$
T_{\max} = \frac{4 M_1 M_2}{(M_1 + M_2)^2}\,E \equiv \gamma E
$$

Rumus ini langsung menjawab perbandingan gas tadi. Kalau $M_1 = M_2$, maka $\gamma = \frac{4M^2}{(2M)^2} = 1$: seluruh energinya berpindah. Kalau $M_1 \ll M_2$, misalnya $\text{He}$ ($4\text{ u}$) ke $\text{Cu}$ ($63{,}5\text{ u}$), nilainya anjlok jadi $\gamma = 0{,}22$. Untuk argon ($39{,}95\text{ u}$): $\gamma = 0{,}962$ untuk $\text{Al}$, $0{,}948$ untuk $\text{Cu}$, $0{,}789$ untuk $\text{Ag}$, dan turun sampai $0{,}587$ untuk $\text{W}$ yang berat. Makanya untuk tungsten orang kadang pindah ke $\text{Kr}$ ($\gamma = 0{,}860$) atau $\text{Xe}$ ($\gamma = 0{,}972$) kalau butuh laju deposisi tinggi (Ohring, 2002).


![[fig04_cascade_gamma.png]]
*Tumbukan elastis lurus, faktor kecocokan massa γ, dan kaskade tumbukan.*

---

## 5. Kaskade tumbukan, dan kenapa syarat lepasnya $E\cos^2\theta > U_s$

Ada satu teka-teki logis di sini: ionnya mendorong *masuk* ke dalam padatan, lalu kenapa atom target malah terlempar *keluar* dari permukaan depan?

Karena satu tumbukan bukan akhir ceritanya. Atom pertama yang kena (*primary knock-on*) menabrak tetangganya, tetangganya menabrak tetangganya lagi, dan terbentuk **kaskade tumbukan** (*collision cascade*) yang bercabang selebar $1\text{–}2\text{ nm}$ (Sigmund, 1969; Ohring, 2002). Setelah beberapa putaran tumbukan, arah momentumnya sudah acak ke segala penjuru, dan sebagian atom yang terpental (*recoil*) bergerak balik ke arah permukaan dari bawah.

Supaya bisa lepas ke ruang vakum, atom di lapisan teratas harus mengalahkan gaya tarik atom-atom di bawahnya. Besarnya disebut **energi ikat permukaan $U_s$**, yang nilainya dekat dengan energi sublimasi: $3{,}4\text{ eV}$ untuk $\text{Al}$, $3{,}5\text{ eV}$ untuk $\text{Cu}$, dan $8{,}9\text{ eV}$ untuk $\text{W}$ (Ohring, 2002).

Misalkan atom permukaan bergerak dengan kecepatan $v$ (energi kinetik $E_r = \frac{1}{2}M_2 v^2$) membentuk sudut $\theta$ terhadap garis tegak lurus (normal) permukaan. Permukaan datar cuma menarik **tegak lurus** ke arah dalam, jadi cuma komponen normal kecepatannya, $v_\perp = v \cos\theta$, yang melawan penghalang $U_s$. Karena energi kinetik sebanding dengan kecepatan **kuadrat**, syarat lepasnya adalah:

$$
E_\perp = \frac{1}{2}M_2 v_\perp^2 = \frac{1}{2}M_2(v\cos\theta)^2 = E_r \cos^2\theta > U_s
$$

Dari syarat ini kelihatan dua hal. Pertama, **cuma satu sampai dua lapisan atom teratas yang bisa lepas ($\sim 0{,}5\text{–}1\text{ nm}$)**; kaskade yang lebih dalam berakhir jadi getaran kisi alias panas. Untuk $\text{Cu}$ di $450\text{ eV}$ (dengan yield $2{,}2$), setiap atom yang lepas "menghabiskan" $450/2{,}2 = 205\text{ eV}$, hampir $60\times$ energi ikatnya yang $3{,}5\text{ eV}$. Sekitar **98% daya masuk habis memanaskan target**, makanya pelat target wajib didinginkan air.

Kedua, **ini bukan pendidihan lokal**. Selama puluhan tahun fisikawan sempat berdebat apakah sputtering sebenarnya cuma penguapan mikroskopis di "titik panas" bekas tumbukan ion. Eksperimen Gottfried Wehner dan rekannya (Laegreid & Wehner, 1961) mematahkan teori titik panas itu. Target kristal tunggal melontarkan atom terutama sepanjang arah kristal yang rapat (*Wehner spots*), padahal penguapan termal selalu isotropik. Ada energi ambang yang tajam. Dan atomnya keluar membawa beberapa eV, yang kalau termal setara suhu puluhan ribu kelvin. Karena mekanismenya transfer momentum dan bukan mendidih, tungsten pun bisa di-sputter di suhu ruang, dan komposisi paduan tetap utuh.

---

## 6. Sputter yield $Y(E)$: membaca teori kaskade Sigmund

Di lab maupun pabrik, pertanyaan yang paling sering muncul: **seberapa cepat lapisan kita tumbuh, dan seberapa cepat target terkikis?** Jawabannya ada di **sputter yield** ($Y$), yaitu rata-rata jumlah atom target yang terlepas untuk setiap ion yang datang:

$$
Y \equiv \frac{\text{atom terlontar}}{\text{ion datang}}
$$

Makin besar $Y$, makin cepat film tumbuh pada arus ion yang sama, dan makin sedikit daya yang terbuang jadi panas. Perbandingan $Y$ antar unsur juga yang nanti menjelaskan kenapa paduan menjaga komposisinya.

Tahun 1969, Peter Sigmund menyelesaikan persamaan transpor Boltzmann untuk kaskade tumbukan linear (berlaku sampai sekitar $1\text{ keV}$) dan mendapatkan (Sigmund, 1969):

$$
Y(E) \approx \frac{3}{4\pi^2}\,\alpha\!\left(\frac{M_2}{M_1}\right)\frac{\gamma E}{U_s}
$$

Tiap suku di rumus ini bisa dibaca langsung: $\gamma E$ adalah anggaran energi yang masuk ke kisi per tumbukan; membaginya dengan $U_s$ menghitung berapa ikatan permukaan yang sanggup dibayar anggaran itu; $\alpha(M_2/M_1) \approx 0{,}2\text{–}0{,}5$ adalah faktor geometri tak berdimensi (diambil dari kecocokan empiris Yamamura & Tawara, 1996) yang membesar saat target jauh lebih berat karena kaskade lebih mudah memantul balik dekat permukaan; dan $\frac{3}{4\pi^2}$ datang dari integrasi atas kerucut lepas $\cos^2\theta$ serta sebaran energi pentalan $1/E_r^2$.

Tren ini cocok dengan data ukur Laegreid & Wehner (1961) pada $500\text{ eV Ar}^+$ (dirangkum di Ohring, 2002). Logam berikatan lemah seperti $\text{Ag}$ ($3{,}1$), $\text{Au}$ ($2{,}4$), dan $\text{Cu}$ ($2{,}35$) ada di puncak, sedangkan logam berikatan kuat seperti $\text{W}$ ($0{,}57$), $\text{Ti}$ ($0{,}51$), $\text{Si}$ ($0{,}50$), dan $\text{C}$ ($0{,}12$) ada di bawah. Di bawah ambang Bohdansky, $E_{\text{th}} \approx 8 U_s (M_1/M_2)^{2/5}$ (sekitar $15\text{–}45\text{ eV}$), tidak ada atom yang lepas (Bohdansky, 1984). Di atas $20\text{–}80\text{ keV}$, ion terkubur terlalu dalam jauh di bawah zona lepas $1\text{ nm}$ dan prosesnya berubah jadi **implantasi ion**. Karena itu industri bekerja di sekitar **$200\text{–}1000\text{ eV}$**, di mana jumlah atom per joule mencapai maksimum.


![[fig05_yield.png]]
*Sputter yield Y(E) pada 500 eV Ar⁺ (Laegreid & Wehner, 1961) dan bentuk kurva universal dari teori kaskade (Bohdansky, 1984).*

---

## 7. Dua inovasi teknologi yang lahir dari fisikanya

### A. Magnetron: kenapa magnet menjebak elektron tapi nggak menjebak $\text{Ar}^+$
Sputtering DC biasa itu lambat ($<0{,}5\text{ nm/s}$) dan butuh tekanan tinggi. **Magnetron planar**, yang mulai dipakai pertengahan 1970-an (Kelly & Arnell, 2000), menaruh magnet permanen di belakang target sehingga terbentuk medan melengkung $B \approx 0{,}03\text{ T}$ sejajar permukaan target. Samakan gaya Lorentz dengan gaya sentripetal untuk mendapatkan **jari-jari Larmor** $r_L$:

$$
e v_\perp B = \frac{m v_\perp^2}{r_L} \implies r_L = \frac{m v_\perp}{e B} = \frac{\sqrt{2 m E_\perp}}{e B}
$$

Kuncinya ada pada $\sqrt{m}$. Ion $\text{Ar}^+$ sekitar $73.000\times$ lebih berat dari elektron, jadi jari-jari putarannya $\sqrt{73.000} \approx 270\times$ lebih besar. Pada $B = 0{,}03\text{ T}$ dan $E_\perp = 10\text{ eV}$, elektron cuma punya $r_{L,e} \approx 0{,}36\text{ mm}$ sehingga langsung terjebak. Medan silang $\mathbf{E}\times\mathbf{B}$ mendorongnya melompat dalam lintasan sikloid kecil mengelilingi jalur tertutup (**racetrack**), mengionisasi jauh lebih banyak argon sehingga laju deposisi naik sekitar **$10\times$** ($1\text{–}10\text{ nm/s}$) pada tekanan rendah ($0{,}1\text{–}1\text{ Pa}$) (Kelly & Arnell, 2000). Ion $\text{Ar}^+$ sebaliknya punya $r_{L,\text{Ar}^+} \approx 96\text{ mm}$, jauh lebih besar dari tebal selubung $3\text{ mm}$, jadi medan magnet nyaris tidak membelokkannya dan ion tetap menghantam target lurus.

### B. RF $13{,}56\text{ MHz}$: kenapa isolator membias dirinya sendiri jadi negatif
Sputtering DC macet total pada isolator seperti $\text{SiO}_2$ atau $\text{MgO}$ karena muatan positif ion menumpuk di permukaan dan menolak ion berikutnya. Solusinya (Chapman, 1980; Ohring, 2002), target diberi tegangan bolak-balik $13{,}56\text{ MHz}$ (pita frekuensi industri ISM, periode $T_{\text{RF}} = 73{,}7\text{ ns}$) lewat kapasitor penghalang atau lewat isolatornya sendiri. Karena kapasitor memblokir arus searah, **tidak ada arus DC bersih** yang boleh mengalir dalam satu siklus:

$$
\int_0^{T_{\text{RF}}} \bigl[I_i - I_e\bigl(V_{\text{target}}(t)\bigr)\bigr]\,dt = 0
$$

Elektron bergerak $270\times$ lebih cepat dari ion ($v \propto 1/\sqrt{m}$), jadi setengah siklus positif membawa banjir elektron sedangkan setengah siklus negatif cuma membawa tetesan ion. Supaya integralnya nol, permukaan target otomatis mengisi muatan negatif kuat ke **self-bias** $V_{\text{dc}} \approx -V_{\text{rf}}$ (sekitar $-505\text{ V}$ untuk amplitudo $500\text{ V}$). Elektron cuma sempat menyentuh permukaan selama $\sim 4\%$ puncak tiap siklus untuk menetralkan muatan, sedangkan ion terlalu lamban untuk mengikuti RF (butuh $\sim 140\text{ ns}$ untuk melintasi selubung, lebih lama dari $T_{\text{RF}}$) sehingga terus tertarik oleh rata-rata negatif $V_{\text{dc}}$. Untuk pelapisan parit sempit dengan kerapatan ekstrem, pengembangan modernnya adalah **HiPIMS** yang memakai pulsa daya sangat tinggi ($\text{kW/cm}^2$) untuk mengionisasi fluks logamnya sendiri (Kouznetsov et al., 1999).


![[fig06_variants.png]]
*(a) Jebakan E×B magnetron: sikloid elektron vs Ar⁺. (b) Self-bias RF pada target isolator, V_dc ≈ −505 V.*

---

## 8. Perjalanan ke substrat: spektrum Thompson, zona Thornton, dan paduan

### A. Kenapa atom sputter tiba $30\text{–}100\times$ lebih berenergi daripada atom evaporasi
Atom yang keluar dari kaskade mengikuti **distribusi energi Thompson** (Thompson, 1968):

$$
f(E) \propto \frac{E}{(E + U_s)^3}
$$

Untuk mencari puncaknya, buat $\frac{df}{dE} = 0$ dengan aturan hasil bagi:

$$
\frac{df}{dE} \propto \frac{1\cdot(E+U_s)^3 - E\cdot 3(E+U_s)^2}{(E+U_s)^6} = 0 \implies (E + U_s) - 3E = 0 \implies E_{\text{peak}} = \frac{U_s}{2}
$$

Untuk $\text{Cu}$ ($U_s = 3{,}5\text{ eV}$) puncaknya di $1{,}75\text{ eV}$, tapi ekor $E^{-2}$ yang panjang menarik mediannya sampai sekitar $8\text{ eV}$, dan $44\%$ atom keluar membawa lebih dari $10\text{ eV}$. Bandingkan dengan evaporasi termal pada $1500\text{ K}$: cuma $2k_B T = 0{,}26\text{ eV}$.

Dalam perjalanan melintasi celah $7\text{ cm}$, seberapa sering atom ini menabrak argon ditentukan oleh **jalan bebas rata-rata**:

$$
\lambda = \frac{k_B T}{\sigma p} = \frac{k_B T}{\pi d^2 p}
$$

Untuk $\text{Cu}$ di $\text{Ar}$ ($d \approx 0{,}31\text{ nm}$), $\lambda = 14\text{ cm}$ pada $0{,}1\text{ Pa}$, tapi anjlok ke $0{,}3\text{ cm}$ pada $5\text{ Pa}$. Tiap tumbukan menyisakan sekitar $1 - \gamma/2 = 53\%$ energinya, jadi sekitar $8$ tumbukan cukup untuk mendinginkannya ke energi termal ($0{,}04\text{ eV}$). Artinya tekanan argon langsung menentukan mikrostruktur dan tegangan lapisan. Di tekanan rendah ($0{,}1\text{–}0{,}5\text{ Pa}$), atom datang lurus dan cepat. Pada **Model Zona Struktur Thornton** ($T/T_m$ terhadap $p$; Thornton, 1974, diperluas oleh Anders, 2010), kondisi ini menghasilkan **Zona T** berupa serat rapat dan halus dengan tegangan tekan akibat *atomic peening* (Thornton & Hoffman, 1989). Di tekanan tinggi ($> 1\text{ Pa}$), atom datang pelan setelah berkali-kali menumbuk gas, membentuk kolom berpori **Zona 1** dan tegangan tarik; titik balik nol tegangannya ada di sekitar $1\text{ Pa}$.


![[fig08_transport.png]]
*(a) Spektrum Thompson (1968) vs evaporasi termal untuk Cu. (b) Tekanan Ar menentukan energi tiba pada jarak 7 cm.*

![[fig09_szm.png]]
*Model Zona Struktur Thornton (1974): mikrostruktur film terhadap T/T_m dan tekanan Ar.*

### B. Kenapa paduan tetap menjaga komposisinya
Ambil target paduan $A\text{–}B$ dengan fraksi bulk $c_A^b$ dan $c_B^b$, di mana $A$ lebih cepat ter-*sputter* ($Y_A > Y_B$). Awalnya fluks yang keluar memang kaya $A$, sehingga lapisan permukaan teratas ($\sim 1\text{ nm}$) kekurangan $A$ (fraksi permukaan $c_A^s$, $c_B^s$). Tapi permukaan target terus terkikis mundur masuk ke bulk dengan laju tetap, jadi dalam **keadaan tunak** apa yang keluar harus sama persis dengan apa yang tersingkap di bawahnya (Ohring, 2002):

$$
\frac{\text{Fluks}_A}{\text{Fluks}_B} = \frac{Y_A\,c_A^s}{Y_B\,c_B^s} = \frac{c_A^b}{c_B^b} \implies \frac{c_A^s}{c_B^s} = \frac{Y_B}{Y_A}\,\frac{c_A^b}{c_B^b}
$$

Cek cepat dengan $\text{Cu–Ni}$ $50:50$ ($Y_{\text{Cu}}/Y_{\text{Ni}} = 1{,}62$): dengan $c_{\text{Cu}}^b / c_{\text{Ni}}^b = 1$, kita dapat $c_{\text{Cu}}^s / (1 - c_{\text{Cu}}^s) = 1/1{,}62$, jadi $c_{\text{Cu}}^s \approx 38{,}2\%$. Lapisan permukaan yang berubah ini stabil setelah sekitar $10^{16}\text{ ion/cm}^2$, kurang dari satu detik *pre-sputtering*. Setelah itu lapisannya tumbuh tepat 50:50.


![[fig10_stress_alloy.png]]
*(a) Tegangan film dari tekan ke tarik di sekitar ~1 Pa (Thornton & Hoffman, 1989). (b) Paduan 50:50 Cu–Ni: permukaan target turun ke ~38% Cu, film tetap 50%.*

---

## 9. Ketika sputtering bertemu persamaan Schrödinger (dan sambungan semikonduktor)

Di sinilah semuanya nyambung balik ke materi FI5131 yang sudah kita pelajari.

### A. Tunnelling 1D lewat penghalang MgO hasil sputter di MRAM (`CoFeB / 1 nm MgO / CoFeB`)
Di MRAM dan *read head* hard disk, elektron menerobos penghalang $\text{MgO}$ hasil RF sputtering setebal sekitar $d \approx 1{,}0\text{ nm}$ (sekitar 5 atom). Di dalam penghalang ($0 \le x \le d$, dengan $U_0 > E$), persamaan Schrödinger 1D bebas waktu

$$
-\frac{\hbar^2}{2m^*}\frac{d^2\psi}{dx^2} + U_0\,\psi(x) = E\,\psi(x)
$$

memberikan eksponensial yang meluruh:

$$
\psi(x) \propto e^{-\kappa x}, \qquad \kappa = \frac{\sqrt{2 m^*(U_0 - E)}}{\hbar}
$$

Jadi transmisinya turun secara eksponensial terhadap ketebalan $d$:

$$
T(d) = \left[1 + \frac{U_0^2 \sinh^2(\kappa d)}{4 E (U_0 - E)}\right]^{-1} \propto e^{-2\kappa d}
$$

Untuk $\text{MgO}$ ($\phi = U_0 - E \approx 0{,}9\text{ eV}$, $m^* \approx 0{,}4\,m_e$), $2\kappa \approx 6{,}2\text{ nm}^{-1}$. Meleset sedikit saja, $\Delta d = 0{,}2\text{ nm}$ (kurang dari satu sel satuan kristal), dan resistansi sambungannya berubah $e^{6{,}2 \times 0{,}2} = e^{1{,}24} \approx 3{,}5\times$. Makanya MRAM bergantung pada magnetron sputtering, yang bisa menjaga ketebalan tetap rata di seluruh wafer.

### B. Sambungan logam–semikonduktor dan kabel chip
Pada **penghalang Schottky** ($\text{Pt}$, $\text{Ni}$, $\text{Au}$ di atas $n\text{-Si}$), tinggi penghalang $\Phi_{Bn} = \Phi_M - \chi_{\text{Si}}$ cuma sesuai teori kalau antarmukanya bersih tanpa oksida, sehingga bias substrat dibalik dulu untuk membersihkan permukaan dengan $\text{Ar}^+$ (*in-situ sputter etch*) sebelum logamnya dilapiskan di vakum yang sama (Ohring, 2002). Untuk **kontak Ohmik** ($\text{Ti/TiN}$ di atas $n^{++}\text{-Si}$), doping berat mempersempit lebar deplesi Poisson $W = \sqrt{\frac{2\varepsilon_s V_{bi}}{e N_D}}$ ke bawah $3\text{ nm}$ agar elektron bebas menerobos dua arah. Sedangkan di jalur tembaga chip, lapisan **penghalang difusi** $\text{TaN/Ta}$ ($2\text{–}5\text{ nm}$) menahan tembaga supaya tidak menyusup ke silikon dan membentuk perangkap rekombinasi **Shockley–Read–Hall** di tengah celah pita.


![[fig11_semiconductor_apps.png]]
*Peran lapisan sputter di perangkat: penghalang terobosan MgO, kontak Schottky/Ohmik, penghalang difusi TaN.*

---

## Ringkasnya (dan kenapa akhirnya selalu Argon)

Selubung $x^{4/3}$, faktor $\gamma$, jebakan $\mathbf{E}\times\mathbf{B}$, ekor Thompson, paduan yang mengoreksi dirinya sendiri, penghalang *tunnelling* $1\text{ nm}$: semuanya keluar dari satu pilihan, yaitu memakai momentum dan bukan panas.

Hitungan tadi juga menjelaskan kenapa argon jadi gas kerja standar (Ohring, 2002; Mattox, 2010). Argon lembam, jadi film tidak teracuni (beda dengan $\text{N}_2$ atau $\text{O}_2$, yang hanya dipakai kalau memang sengaja membuat senyawa lewat *reactive sputtering*). Massanya membuat $\gamma$ mendekati $1$ untuk logam yang paling sering dipakai ($0{,}96$ untuk $\text{Al}$, $0{,}95$ untuk $\text{Cu}$, dibanding $0{,}22$ untuk $\text{He}$). Energi ionisasinya ($15{,}76\text{ eV}$) cukup rendah untuk menjaga plasma tetap menyala. Dan harganya murah. Kripton dan xenon sedikit lebih baik untuk target berat seperti tungsten atau emas, tapi jauh lebih mahal, jadi di kebanyakan pabrik argon tetap menang.

---

## Referensi

1. M. Ohring, *Materials Science of Thin Films*, 2nd ed., Chapter 5 (Academic Press, 2002).
2. B. Chapman, *Glow Discharge Processes: Sputtering and Plasma Etching* (Wiley, 1980).
3. D. M. Mattox, *Handbook of Physical Vapor Deposition (PVD) Processing*, 2nd ed. (Elsevier, 2010).
4. N. Laegreid & G. K. Wehner, "Sputtering yields of metals for $\text{Ar}^+$ and $\text{Ne}^+$ ions with energies from 50 to 600 eV", *J. Appl. Phys.* **32**, 365 (1961).
5. P. Sigmund, "Theory of Sputtering. I. Sputtering Yield of Amorphous and Polycrystalline Targets", *Phys. Rev.* **184**, 383 (1969).
6. M. W. Thompson, "II. The energy spectrum of ejected atoms during the high energy sputtering of gold", *Phil. Mag.* **18**, 377 (1968).
7. J. Bohdansky, "A universal relation for the sputtering yield of monatomic solids at normal ion incidence", *Nucl. Instrum. Meth. B* **2**, 587 (1984).
8. Y. Yamamura & H. Tawara, "Energy dependence of ion-induced sputtering yields from monatomic solids at normal incidence", *At. Data Nucl. Data Tables* **62**, 149 (1996).
9. J. A. Thornton, "Influence of apparatus geometry and deposition conditions on the structure and topography of thick sputtered coatings", *J. Vac. Sci. Technol.* **11**, 666 (1974).
10. A. Anders, "A structure zone diagram including plasma-based deposition and ion etching", *Thin Solid Films* **518**, 4087 (2010).
11. J. A. Thornton & D. W. Hoffman, "Stress-related effects in thin films", *Thin Solid Films* **171**, 5 (1989).
12. P. J. Kelly & R. D. Arnell, "Magnetron sputtering: a review of recent developments and applications", *Vacuum* **56**, 159 (2000).
13. V. Kouznetsov et al., "A novel pulsed magnetron sputter technique utilizing very high target power densities", *Surf. Coat. Technol.* **122**, 290 (1999).

---

_versi panjang dari presentasi kelompokku di FI5131 Material Elektronik (Prof. Mikrajuddin). kalau ada yang kelihatan keliru, kabari aku aja, selalu senang diajak ngobrol._

---
title: "Lab Sputtering"
description: "Visualisasi interaktif sputtering: faktor kecocokan massa γ, kurva sputter yield Y(E), dan lintasan elektron di magnetron."
tags:
  - fi5131-classwork
  - lab-interaktif
  - sputtering
aliases:
  # old URLs from before the folder became 04 (root-relative: no leading ./ or ../)
  - "Areas/Research/Electronic-Materials-FI5131-Class-Work/03-Lab-Interaktif/01-Lab-Sputtering"
  - "areas/research/electronic-materials-fi5131-class-work/03-lab-interaktif/01-lab-sputtering"
publish: true
---

Lab ini menemani bagian [[Areas/Research/Electronic Materials FI5131 Class Work/01 Deposisi Fisis (PVD)/01 Sputtering/index|Sputtering]]. Penjelasan lengkap dan penurunan rumusnya ada di artikel [[Sputtering - Dari Analogi Biliar Atomik hingga Persamaan Schrödinger|Sputtering: Dari Analogi Biliar Atomik hingga Persamaan Schrödinger]].

<iframe src="lab-sputtering.htm" title="Lab interaktif sputtering" style="width:100%;height:1650px;border:0;" loading="lazy">Halaman interaktif ini membutuhkan dukungan iframe dan JavaScript.</iframe>

### Yang perlu diperhatikan

- **Faktor kecocokan massa.** Energi maksimum yang bisa diberikan ion bermassa $M_1$ ke atom target bermassa $M_2$ dalam satu tumbukan sentral adalah $\gamma E$, dengan $\gamma = \dfrac{4M_1M_2}{(M_1+M_2)^2}$. Nilainya 1 saat $M_1 = M_2$. Coba He⁺ ke Au: ion ringan memantul balik dan hanya memberi sedikit energi.
- ***Sputter yield*.** Teori kaskade Sigmund memberi $Y(E) \approx \dfrac{3}{4\pi^2}\,\alpha\,\dfrac{\gamma E}{U_s}$ untuk energi sampai sekitar 1 keV. Di bawah energi ambang $E_{\text{th}} \approx 8U_s(M_1/M_2)^{2/5}$ tidak ada atom yang lepas. Bandingkan kurva model dengan titik data Ar⁺ 500 eV: model cocok untuk logam berikatan lemah (Cu, Ag, Au) dan terlalu tinggi untuk target ringan berikatan kuat (Si, C).
- **Magnetron.** Elektron yang lepas dari katoda didorong medan listrik menjauhi target. Dengan medan magnet sejajar permukaan, elektron bergerak sikloid dan terus kembali ke zona plasma, dengan tinggi lompatan sekitar $2mE/(eB^2)$. Jalur yang lebih panjang berarti lebih banyak ionisasi Ar, sehingga plasma bisa dijaga pada tekanan lebih rendah.

### Rujukan

- Sigmund, P. (1969). Theory of sputtering. I. *Physical Review*, 184, 383–416.
- Bohdansky, J. (1984). A universal relation for the sputtering yield of monatomic solids at normal ion incidence. *Nuclear Instruments and Methods B*, 2, 587–591.
- Laegreid, N., & Wehner, G. K. (1961). Sputtering yields of metals for Ar⁺ and Ne⁺ ions with energies from 50 to 600 eV. *Journal of Applied Physics*, 32, 365–369.
- Ohring, M. (2002). *Materials Science of Thin Films* (2nd ed.). Academic Press.

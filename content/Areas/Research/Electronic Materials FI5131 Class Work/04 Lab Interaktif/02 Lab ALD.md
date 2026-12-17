---
title: "Lab ALD"
description: "Visualisasi interaktif atomic layer deposition: satu siklus TMA/H₂O, kurva saturasi self-limiting, dan lapisan konformal di parit."
tags:
  - fi5131-classwork
  - lab-interaktif
  - ald
aliases:
  # old URLs from before the folder became 04 (root-relative: no leading ./ or ../)
  - "Areas/Research/Electronic-Materials-FI5131-Class-Work/03-Lab-Interaktif/02-Lab-ALD"
  - "areas/research/electronic-materials-fi5131-class-work/03-lab-interaktif/02-lab-ald"
publish: true
---

Lab ini menemani bagian [[Areas/Research/Electronic Materials FI5131 Class Work/02 Deposisi Kimia (CVD)/04 ALD/index|ALD]]. Slide aslinya ada di [[Atomic Layer Deposition (ALD)]].

<iframe src="lab-ald.htm" title="Lab interaktif ALD" style="width:100%;height:1500px;border:0;" loading="lazy">Halaman interaktif ini membutuhkan dukungan iframe dan JavaScript.</iframe>

### Yang perlu diperhatikan

- **Satu siklus, empat tahap.** Pulse TMA, purge, pulse H₂O, purge. Reaksi permukaannya (disederhanakan): $\text{–OH} + \text{Al(CH}_3)_3 \rightarrow \text{–O–Al(CH}_3)_2 + \text{CH}_4$, lalu $\text{–Al–CH}_3 + \text{H}_2\text{O} \rightarrow \text{–Al–OH} + \text{CH}_4$. Perhatikan molekul yang datang ke gugus yang sudah bereaksi: ia memantul, tidak menempel.
- ***Self-limiting*.** Cakupan permukaan mengikuti $\theta(t) = 1 - e^{-t/\tau}$. Setelah jenuh, pulse yang lebih lama tidak menambah tebal. Inilah beda utama ALD dengan CVD biasa, yang tebalnya terus naik selama gas dialirkan.
- **Tebal dari jumlah siklus.** $d = \text{GPC} \times N$. Untuk Al₂O₃ dari TMA/H₂O, GPC sekitar 1,1 Å per siklus, jadi 100 siklus menghasilkan sekitar 11 nm. Karena setiap permukaan yang terjangkau gas menerima jumlah yang sama, lapisannya konformal, bahkan di dalam parit yang dalam.

### Rujukan

- George, S. M. (2010). Atomic layer deposition: An overview. *Chemical Reviews*, 110, 111–131.
- Puurunen, R. L. (2005). Surface chemistry of atomic layer deposition: A case study for the trimethylaluminum/water process. *Journal of Applied Physics*, 97, 121301.
- Johnson, R. W., Hultqvist, A., & Bent, S. F. (2014). A brief review of atomic layer deposition: from fundamentals to applications. *Materials Today*, 17(5), 236–246.

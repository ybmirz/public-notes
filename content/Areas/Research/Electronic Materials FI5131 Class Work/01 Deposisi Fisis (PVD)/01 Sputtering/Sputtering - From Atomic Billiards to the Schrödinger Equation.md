---
title: "Sputtering: From Atomic Billiards to the Schrödinger Equation"
description: "The long version of my FI5131 group talk on sputtering. A no-physics intro first, then every equation behind it derived step by step with full literature citations."
date: 2026-12-02
lang: en
tags:
  - research-notes
  - electronic-materials
  - semiconductor-physics
  - sputtering
  - thin-films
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
order: 2
conversion: authored
aliases:
  - "../../../FI5131-Sputtering/Sputtering---From-Atomic-Billiards-to-the-Schrödinger-Equation"
draft: false
body_sha256: "af17114f454364147bd0ccda379972e0c9b2822a196552dc07d7544788b393a0"
publish: true
---

> _this started as an 8–10 minute group talk for FI5131 Material Elektronik. ten minutes was not enough, so here's the long version._

> [!info] Baca dalam Bahasa Indonesia
> This post is also available in Indonesian: [[Sputtering - Dari Analogi Biliar Atomik hingga Persamaan Schrödinger|Versi Bahasa Indonesia]]. The diagram labels are in Indonesian, taken straight from my slides.

Grab your phone and tilt the screen under a lamp for a second.

The glass you're touching is see-through, and it also conducts electricity. That's a thin film of indium tin oxide (ITO) sitting on top. Inside the chip underneath, copper wires are kept away from the silicon by a barrier about 15 atoms thick. In MRAM (a newer kind of magnetic memory), electrons get across an oxide wall about 5 atoms thick by tunnelling through it.

So how do you coat a whole wafer (the thin silicon disc chips are built on) with a layer only a few dozen atoms thick, evenly from edge to edge? Melting and spreading it like glass doesn't work at that scale. The standard industrial method never melts anything. You knock atoms off a solid block, one collision at a time. That's **sputtering** (Ohring, 2002; Mattox, 2010).

> [!summary] The short version (no math yet)
> Fire argon ions at a solid plate of the material you want (the **target**). They hit the surface like a cue ball on a break and knock atoms loose. Those atoms fly across a near-vacuum and stick to whatever you're coating (the **substrate**), building the film up atom by atom.

This post has two halves. Part I is for anyone, no physics background needed. Part II follows the arc of the talk and derives every equation from scratch, along with what each step actually means physically. Skip to whichever one you came for.

---

# Part I: The Intuitive Picture

## 1. Why not just boil the metal?

This was my first thought too: heat the metal in a vacuum until it evaporates, and let the vapour condense on the glass, like steam fogging up a bathroom mirror. That method exists (**thermal evaporation**) and it's used a lot, but for electronics it runs into three problems (Ohring, 2002):

1. Some metals basically won't boil. Tungsten ($\text{W}$), which is all over modern chips, only *melts* at $3{,}422\,{}^\circ\text{C}$, more than half the temperature of the Sun's surface.
2. Alloys lose their recipe. Boil wine and the alcohol leaves first. Same with an alloy: the more volatile metal evaporates first, so the film ends up with a different composition than what you started with.
3. Evaporated atoms land too softly. They arrive with about $0.2\text{ eV}$, drifting down like snow, so the film ends up with small gaps and doesn't stick as well.

Sputtering goes around all three. If heating the atoms out is the problem, knock them out instead.


![[fig01_taxonomy.png]]
*Where sputtering sits among thin-film deposition methods.*

## 2. Inside the chamber (and what the target actually is)

At the centre of a sputtering machine sits the **target**: a solid plate of whatever material you want to turn into a thin film (copper, titanium, an oxide, or an alloy). It's wired as the negative electrode (**cathode**) and water-cooled from behind. Facing it, $5\text{–}10\text{ cm}$ away, is the **substrate**: the silicon wafer, glass panel, or drill bit you're coating.

First, pumps bring the steel chamber down to about $10^{-5}\text{ Pa}$, roughly a ten-billionth of atmospheric pressure, to get rid of water vapour and oxygen that would contaminate the film. Then a little **argon** is let back in ($0.1\text{–}1\text{ Pa}$), and the target is biased between $-300$ and $-600\text{ V}$. That's the working range of industrial magnetrons: enough to keep the plasma lit and knock atoms loose, but not so much that most of the power goes into heating the target (Ohring, 2002; Kelly & Arnell, 2000). I'll use $-450\text{ V}$ as the midpoint throughout.

A purple-blue glow lights up: a **plasma**. Positive argon ions ($\text{Ar}^+$) speed toward the negative target, hit it, and knock neutral target atoms across the gap onto the substrate.

Why argon and not another gas? It's a noble gas, so it won't react with the target or pollute the film. At $40\text{ u}$ its mass sits close to the metals people deposit most ($\text{Al}$ 27, $\text{Ti}$ 48, $\text{Cu}$ 64), while helium ($4\text{ u}$) is a ping-pong ball against a bowling ball. And it's cheap: $0.93\%$ of the air you're breathing is argon (Ohring, 2002). The collision math in section 4 shows why the mass matters.


![[fig02_chamber.png]]
*Inside the chamber: Ar plasma between the negative target and the substrate.*

---

That's the whole idea without equations. From here on I follow the arc of the talk and derive each equation from scratch, defining every symbol as it shows up. (this is the part that took me the longest to get right, so bear with me)

---

# Part II: The Physics, Step by Step

## 3. Glow discharge and the cathode sheath: where do the $-450\text{ V}$ go?

Any gas has a few stray free electrons floating around (cosmic rays, for one). Once the electric field speeds one up past argon's ionisation energy ($E_i = 15.76\text{ eV}$), it can knock out a second electron:

$$
\text{Ar} + e^- \longrightarrow \text{Ar}^+ + 2e^-
$$

Now there are two electrons, both get accelerated, and it snowballs into an **avalanche**. When $\text{Ar}^+$ ions hit the negative target they also knock out secondary electrons (about $\gamma_{se} \approx 0.1$ per ion), and those keep the glow discharge running on its own (Chapman, 1980; Ohring, 2002). This only works inside a specific window of pressure times gap distance, $p \cdot d$, described by **Paschen's law** (Chapman, 1980): too low and electrons cross without meeting an argon atom; too high and they collide before ever gaining $15.76\text{ eV}$.

Here's the question I got stuck on while reading the literature: the target sits at $-450\text{ V}$ and the chamber wall is grounded at $0\text{ V}$. Where does that voltage actually drop?

Not evenly across the chamber. Because the plasma is full of mobile electrons, it conducts well and the electric field inside it is close to zero ($E \approx 0$), sitting at a small positive potential $V_p \approx +5\text{–}10\text{ V}$. Nearly all of the applied voltage therefore drops across a thin dark layer right in front of the target, only $d_s \approx 2\text{–}5\text{ mm}$ thick. That layer is the **cathode sheath** or dark space (Chapman, 1980; Ohring, 2002).

Three basic laws give the shape of the potential $V(x)$ inside it, assuming ions don't collide on the way across:
1. **Energy conservation for the ion** (charge $+e$, mass $M_1$): $\frac{1}{2}M_1 v_i^2 = e(V_p - V(x))$, so $v_i(x) \propto (V_p - V)^{1/2}$.
2. **Current continuity.** The ion current density $J_i = e n_i(x) v_i(x)$ is the same everywhere, so as ions speed up their density drops: $n_i(x) = \frac{J_i}{e v_i(x)} \propto (V_p - V)^{-1/2}$.
3. **Poisson's equation** for the layer of positive space charge (the negative target pushes electrons away, leaving only ions):

$$
\frac{d^2 V}{dx^2} = -\frac{e\,n_i(x)}{\varepsilon_0} \propto -(V_p - V)^{-1/2}
$$

Integrate twice with $V(0) = V_d$ at the target and zero field at the plasma edge $x = d_s$, and you get the **Child–Langmuir law** (Chapman, 1980; Mattox, 2010):

$$
J_i = \frac{4\varepsilon_0}{9}\sqrt{\frac{2e}{M_1}}\,\frac{(V_p - V_d)^{3/2}}{d_s^2}, \qquad V(x) = V_p - (V_p - V_d)\left(1 - \frac{x}{d_s}\right)^{4/3}
$$

Physically, the sheath works like a slingshot. Any $\text{Ar}^+$ ion that wanders out of the plasma into the sheath gets accelerated straight into the target, arriving with

$$
E_{\text{ion}} \approx e\bigl(|V_d| + V_p\bigr)
$$

Turning the power supply to $-450\text{ V}$ directly sets how hard the ions hit: about $450\text{ eV}$.


![[fig03_sheath.png]]
*The cathode sheath: nearly all of the applied voltage drops across a few millimetres at the target.*

---

## 4. Elastic collisions: deriving the mass-match factor $\gamma$

The cathode sheath just fired an $\text{Ar}^+$ ion straight into the target at roughly $450\text{ eV}$. Next question: **when that ion smacks into a target atom, how much of its $450\text{ eV}$ actually transfers over?**

This is where the billiards picture becomes quantitative. A cue ball hitting an identical ball head-on stops dead and hands over all of its kinetic energy; a ping-pong ball hitting a bowling ball bounces right back and barely moves it. Let's work out the exact fraction.

Take an ion with mass $M_1$, speed $v_1$, and kinetic energy $E = \frac{1}{2}M_1 v_1^2$. It hits a resting target atom of mass $M_2$ ($v_2 = 0$) head-on. Call their speeds afterwards $v_1'$ and $v_2'$.

Two conservation laws, **momentum** and **kinetic energy** (Ohring, 2002):

$$
M_1 v_1 = M_1 v_1' + M_2 v_2' \tag{1}
$$

$$
\frac{1}{2}M_1 v_1^2 = \frac{1}{2}M_1 v_1'^2 + \frac{1}{2}M_2 v_2'^2 \tag{2}
$$

The algebra, step by step:
- Move all $M_1$ terms to the left:
  $$
  M_1(v_1 - v_1') = M_2 v_2' \tag{1a}
  $$
  $$
  M_1(v_1^2 - v_1'^2) = M_2 v_2'^2 \implies M_1(v_1 - v_1')(v_1 + v_1') = M_2 v_2'^2 \tag{2a}
  $$
- Why factor $(v_1^2 - v_1'^2)$? Because dividing (2a) by (1a) cancels $M_1(v_1 - v_1')$ in one go, turning a quadratic into a linear equation:
  $$
  v_1 + v_1' = v_2' \implies v_1' = v_2' - v_1
  $$
- Put $v_1'$ back into (1) and solve for the struck atom's speed $v_2'$:
  $$
  M_1 v_1 = M_1(v_2' - v_1) + M_2 v_2' \implies 2 M_1 v_1 = (M_1 + M_2)v_2' \implies v_2' = \frac{2 M_1}{M_1 + M_2}\,v_1
  $$

Plug $v_2'$ into the target atom's kinetic energy, $T_{\max} = \frac{1}{2}M_2 v_2'^2$:

$$
T_{\max} = \frac{1}{2}M_2 \left(\frac{2 M_1}{M_1 + M_2}\right)^2 v_1^2 = \frac{4 M_1 M_2}{(M_1 + M_2)^2}\left(\frac{1}{2}M_1 v_1^2\right)
$$

Since $E = \frac{1}{2}M_1 v_1^2$, we get the **energy-transfer factor $\gamma$**:

$$
T_{\max} = \frac{4 M_1 M_2}{(M_1 + M_2)^2}\,E \equiv \gamma E
$$

Plug in real numbers. When $M_1 = M_2$, $\gamma = 1$ (100% transfer). When $M_1 \ll M_2$, like $\text{He}$ ($4\text{ u}$) hitting $\text{Cu}$ ($63.5\text{ u}$), $\gamma$ drops to $0.22$. For argon ($39.95\text{ u}$), $\gamma = 0.962$ on $\text{Al}$, $0.948$ on $\text{Cu}$, $0.789$ on $\text{Ag}$, and $0.587$ on heavy $\text{W}$. That's why people sometimes switch to $\text{Kr}$ ($\gamma = 0.860$) or $\text{Xe}$ ($\gamma = 0.972$) for tungsten when they need a high deposition rate (Ohring, 2002).


![[fig04_cascade_gamma.png]]
*Head-on elastic collision, the mass-match factor γ, and the collision cascade.*

---

## 5. Collision cascades, and why escape needs $E\cos^2\theta > U_s$

This part confused me at first. The ion pushes *into* the solid, so why do atoms come flying *out* of the front?

Because one collision isn't the end of it. The first atom hit (the *primary knock-on*) hits its neighbours, they hit theirs, and you get a branching **collision cascade** about $1\text{–}2\text{ nm}$ across (Sigmund, 1969; Ohring, 2002). After a few rounds, momentum is pointing every which way, and some recoils head back up toward the surface from below.

To get out into the vacuum, a surface atom has to beat the pull of the atoms underneath it. That's the **surface binding energy $U_s$**, roughly equal to the sublimation energy: $3.4\text{ eV}$ for $\text{Al}$, $3.5\text{ eV}$ for $\text{Cu}$, $8.9\text{ eV}$ for $\text{W}$ (Ohring, 2002).

Say a surface atom moves with speed $v$ (kinetic energy $E_r = \frac{1}{2}M_2 v^2$) at an angle $\theta$ from the surface normal. A flat surface only pulls **perpendicular** to itself, so only the normal component $v_\perp = v \cos\theta$ fights the barrier. Kinetic energy goes as velocity **squared**, so the escape condition is:

$$
E_\perp = \frac{1}{2}M_2 v_\perp^2 = \frac{1}{2}M_2(v\cos\theta)^2 = E_r \cos^2\theta > U_s
$$

Two things follow. First, only the top layer or two can escape ($\sim 0.5\text{–}1\text{ nm}$); deeper cascades just turn into lattice heat. For $\text{Cu}$ at $450\text{ eV}$ ($Y = 2.2$), each ejected atom "costs" $450/2.2 = 205\text{ eV}$, almost $60\times$ its $3.5\text{ eV}$ binding energy. Roughly **98% of the power heats the target**, which is why targets are always water-cooled.

Second, **it isn't local boiling**. For decades people argued that sputtering was just microscopic evaporation from a hot spot where the ion landed. Gottfried Wehner and colleagues settled it (Laegreid & Wehner, 1961). Single-crystal targets eject atoms preferentially along close-packed crystal directions (*Wehner spots*), while evaporation would be isotropic. There's a sharp threshold energy. And atoms leave with several eV, which would mean tens of thousands of kelvins if it were thermal. Because ejection is momentum transfer and not boiling, you can sputter tungsten at room temperature and keep alloy recipes intact.

---

## 6. Sputter yield $Y(E)$: reading Sigmund's cascade theory

In any lab or fab, the first question is: **how fast does the film grow, and how fast does the target wear out?** The answer is the **sputter yield** ($Y$), the average number of atoms knocked out per incoming ion:

$$
Y \equiv \frac{\text{atoms ejected}}{\text{incident ions}}
$$

A higher $Y$ means faster coating at the same ion current and less power wasted as heat. Comparing $Y$ across elements is also what explains, later, why alloys keep their composition.

In 1969 Peter Sigmund solved the Boltzmann transport equation for linear collision cascades (good up to about $1\text{ keV}$) and got (Sigmund, 1969):

$$
Y(E) \approx \frac{3}{4\pi^2}\,\alpha\!\left(\frac{M_2}{M_1}\right)\frac{\gamma E}{U_s}
$$

You can read each piece directly: $\gamma E$ is the energy budget handed to the lattice; dividing by $U_s$ counts how many surface bonds that budget can pay for; $\alpha(M_2/M_1) \approx 0.2\text{–}0.5$ is a dimensionless geometry factor (fitted empirically by Yamamura & Tawara, 1996) that grows with $M_2/M_1$ because heavy targets bounce cascades back near the surface; and $\frac{3}{4\pi^2}$ comes from integrating over the $\cos^2\theta$ escape cone and the $1/E_r^2$ recoil spectrum.

That matches Laegreid & Wehner's (1961) measured yields at $500\text{ eV Ar}^+$ (tabulated in Ohring, 2002). Loosely bound $\text{Ag}$ ($3.1$), $\text{Au}$ ($2.4$), and $\text{Cu}$ ($2.35$) sit at the top, while tightly bound $\text{W}$ ($0.57$), $\text{Ti}$ ($0.51$), $\text{Si}$ ($0.50$), and $\text{C}$ ($0.12$) sit at the bottom. Below Bohdansky's threshold, $E_{\text{th}} \approx 8 U_s (M_1/M_2)^{2/5}$ (about $15\text{–}45\text{ eV}$), nothing comes out (Bohdansky, 1984). Above $20\text{–}80\text{ keV}$, ions bury themselves well below the $1\text{ nm}$ escape zone and you're doing **ion implantation** instead. Industry works around **$200\text{–}1000\text{ eV}$**, where atoms per joule peaks.


![[fig05_yield.png]]
*Sputter yield Y(E) at 500 eV Ar⁺ (Laegreid & Wehner, 1961) and universal cascade shape (Bohdansky, 1984).*

---

## 7. Two engineering upgrades that fall out of the physics

### A. Magnetrons: why the magnets catch electrons but not $\text{Ar}^+$
Plain DC diode sputtering is slow ($<0.5\text{ nm/s}$) and needs high gas pressure. The **planar magnetron**, in use since the mid-1970s (Kelly & Arnell, 2000), puts permanent magnets behind the target to create an arched field, $B \approx 0.03\text{ T}$, running parallel to the surface. Set the magnetic Lorentz force equal to the centripetal force to get the **Larmor radius** $r_L$:

$$
e v_\perp B = \frac{m v_\perp^2}{r_L} \implies r_L = \frac{m v_\perp}{e B} = \frac{\sqrt{2 m E_\perp}}{e B}
$$

The key is $\sqrt{m}$. An $\text{Ar}^+$ ion is about $73{,}000\times$ heavier than an electron, so its turning circle is $\sqrt{73{,}000} \approx 270\times$ larger. At $B = 0.03\text{ T}$ and $E_\perp = 10\text{ eV}$, electrons have $r_{L,e} \approx 0.36\text{ mm}$ and get tightly trapped. Crossed $\mathbf{E}\times\mathbf{B}$ fields push them in cycloid hops around a closed loop (the **racetrack**), ionising far more argon and lifting deposition rates about **$10\times$** ($1\text{–}10\text{ nm/s}$) at lower pressure ($0.1\text{–}1\text{ Pa}$) (Kelly & Arnell, 2000). $\text{Ar}^+$ ions, on the other hand, have $r_{L,\text{Ar}^+} \approx 96\text{ mm}$, far bigger than the $3\text{ mm}$ sheath, so the magnets barely bend them and they hit the target straight on.

### B. RF at $13.56\text{ MHz}$: why insulators bias themselves negative
DC sputtering stalls on insulators like $\text{SiO}_2$ or $\text{MgO}$ because positive ion charge piles up on the surface and repels further ions. Driving the target with an alternating $13.56\text{ MHz}$ voltage (an internationally reserved ISM band, period $T_{\text{RF}} = 73.7\text{ ns}$) through a blocking capacitor (or through the insulator itself) enforces **zero net DC current** over each cycle (Chapman, 1980; Ohring, 2002):

$$
\int_0^{T_{\text{RF}}} \bigl[I_i - I_e\bigl(V_{\text{target}}(t)\bigr)\bigr]\,dt = 0
$$

Electrons move $270\times$ faster than ions ($v \propto 1/\sqrt{m}$), so positive swings flood the target with electrons while negative swings deliver only a trickle of ions. For the integral to vanish, the target charges strongly negative to a **self-bias** $V_{\text{dc}} \approx -V_{\text{rf}}$ (about $-505\text{ V}$ for a $500\text{ V}$ amplitude). Electrons reach the surface only during the top $\sim 4\%$ of each cycle to neutralise it, while slow ions (needing $\sim 140\text{ ns}$ to cross the sheath, longer than $T_{\text{RF}}$) feel the steady negative average $V_{\text{dc}}$ and keep sputtering continuously. For very dense coatings and deep chip trenches, **HiPIMS** applies short $\text{kW/cm}^2$ pulses to ionise the sputtered metal flux itself (Kouznetsov et al., 1999).


![[fig06_variants.png]]
*(a) Magnetron E×B trap: electron cycloids vs Ar⁺. (b) RF self-bias on an insulating target, V_dc ≈ −505 V.*

---

## 8. Getting to the substrate: Thompson's spectrum, Thornton's zones, and alloys

### A. Why sputtered atoms arrive $30\text{–}100\times$ more energetic than evaporated ones
Sputtered atoms leave with **Thompson's energy distribution** (Thompson, 1968):

$$
f(E) \propto \frac{E}{(E + U_s)^3}
$$

Set $\frac{df}{dE} = 0$ with the quotient rule to locate the peak:

$$
\frac{df}{dE} \propto \frac{1\cdot(E+U_s)^3 - E\cdot 3(E+U_s)^2}{(E+U_s)^6} = 0 \implies (E + U_s) - 3E = 0 \implies E_{\text{peak}} = \frac{U_s}{2}
$$

For $\text{Cu}$ ($U_s = 3.5\text{ eV}$) the peak sits at $1.75\text{ eV}$, but the long $E^{-2}$ tail pulls the median up to around $8\text{ eV}$, with $44\%$ leaving above $10\text{ eV}$. Compare that with thermal evaporation at $1500\text{ K}$: $2k_B T = 0.26\text{ eV}$.

Across a $7\text{ cm}$ gap, gas collisions depend on the **mean free path**:

$$
\lambda = \frac{k_B T}{\sigma p} = \frac{k_B T}{\pi d^2 p}
$$

For $\text{Cu}$ in $\text{Ar}$ ($d \approx 0.31\text{ nm}$), $\lambda = 14\text{ cm}$ at $0.1\text{ Pa}$ vs $0.3\text{ cm}$ at $5\text{ Pa}$. Each collision keeps about $1 - \gamma/2 = 53\%$ of the energy, so $\sim 8$ collisions cool an atom to thermal ($0.04\text{ eV}$). Pressure therefore sets the film's microstructure and stress. At low pressure ($0.1\text{–}0.5\text{ Pa}$), atoms arrive straight and fast. On **Thornton's Structure Zone Model** ($T/T_m$ vs $p$; Thornton, 1974, extended by Anders, 2010), that lands in **Zone T** (dense, smooth fibres) with **compressive stress** from *atomic peening* (Thornton & Hoffman, 1989). At high pressure ($> 1\text{ Pa}$), thermalised arrivals form porous **Zone 1** columns and **tensile stress**, crossing zero around $1\text{ Pa}$.


![[fig08_transport.png]]
*(a) Thompson spectrum (1968) vs thermal evaporation for Cu. (b) How Ar pressure sets arrival energy across a 7 cm gap.*

![[fig09_szm.png]]
*Thornton's Structure Zone Model (1974): film microstructure vs T/T_m and Ar pressure.*

### B. Why alloys keep their exact composition
Take an alloy target $A\text{–}B$ with bulk fractions $c_A^b$ and $c_B^b$, where $A$ sputters faster ($Y_A > Y_B$). At first the flux coming off is rich in $A$, so the top $\sim 1\text{ nm}$ of the surface runs low on $A$ (surface fractions $c_A^s$, $c_B^s$). Because the surface erodes steadily into the bulk, **steady-state mass conservation** forces what leaves to match what's being uncovered underneath (Ohring, 2002):

$$
\frac{\text{Flux}_A}{\text{Flux}_B} = \frac{Y_A\,c_A^s}{Y_B\,c_B^s} = \frac{c_A^b}{c_B^b} \implies \frac{c_A^s}{c_B^s} = \frac{Y_B}{Y_A}\,\frac{c_A^b}{c_B^b}
$$

Quick check with $50:50$ $\text{Cu–Ni}$ ($Y_{\text{Cu}}/Y_{\text{Ni}} = 1.62$): setting $c_{\text{Cu}}^b / c_{\text{Ni}}^b = 1$ gives $c_{\text{Cu}}^s / (1 - c_{\text{Cu}}^s) = 1/1.62$, so $c_{\text{Cu}}^s \approx 38.2\%$. The altered surface layer settles after about $10^{16}\text{ ions/cm}^2$, under a second of pre-sputtering. After that, the film grows at exactly 50:50.


![[fig10_stress_alloy.png]]
*(a) Film stress from compressive to tensile around ~1 Pa (Thornton & Hoffman, 1989). (b) 50:50 Cu–Ni: the surface settles at ~38% Cu while the film stays 50%.*

---

## 9. Where sputtering meets the Schrödinger equation (and semiconductor junctions)

This is where it loops back to what we've been doing in FI5131.

### A. 1D tunnelling through a sputtered MgO barrier in MRAM (`CoFeB / 1 nm MgO / CoFeB`)
In MRAM and hard-disk read heads, electrons tunnel through an RF-sputtered $\text{MgO}$ barrier about $d \approx 1.0\text{ nm}$ thick (around 5 atoms). Inside the barrier ($0 \le x \le d$, with $U_0 > E$), the 1D time-independent Schrödinger equation

$$
-\frac{\hbar^2}{2m^*}\frac{d^2\psi}{dx^2} + U_0\,\psi(x) = E\,\psi(x)
$$

gives a decaying exponential:

$$
\psi(x) \propto e^{-\kappa x}, \qquad \kappa = \frac{\sqrt{2 m^*(U_0 - E)}}{\hbar}
$$

So transmission drops exponentially with thickness $d$:

$$
T(d) = \left[1 + \frac{U_0^2 \sinh^2(\kappa d)}{4 E (U_0 - E)}\right]^{-1} \propto e^{-2\kappa d}
$$

For $\text{MgO}$ ($\phi = U_0 - E \approx 0.9\text{ eV}$, $m^* \approx 0.4\,m_e$), $2\kappa \approx 6.2\text{ nm}^{-1}$. Miss the thickness by just $\Delta d = 0.2\text{ nm}$ (less than one crystal unit cell) and the junction resistance shifts by $e^{6.2 \times 0.2} = e^{1.24} \approx 3.5\times$. That's why MRAM leans on magnetron sputtering to keep thickness uniform across an entire wafer.

### B. Metal–semiconductor junctions and chip wiring
For **Schottky barriers** ($\text{Pt}$, $\text{Ni}$, $\text{Au}$ on $n\text{-Si}$), the barrier height $\Phi_{Bn} = \Phi_M - \chi_{\text{Si}}$ only matches theory on an oxide-free interface, so the substrate bias is flipped first to clean the surface with $\text{Ar}^+$ (*in-situ sputter etch*), and the metal goes down right after without breaking vacuum (Ohring, 2002). For **Ohmic contacts** ($\text{Ti/TiN}$ on $n^{++}\text{-Si}$), heavy doping shrinks the Poisson depletion width $W = \sqrt{\frac{2\varepsilon_s V_{bi}}{e N_D}}$ below $3\text{ nm}$, thin enough for electrons to tunnel freely both ways. And in chip wiring, $2\text{–}5\text{ nm}$ **diffusion barriers** ($\text{TaN/Ta}$) stop copper from diffusing into silicon and creating mid-gap **Shockley–Read–Hall** traps.


![[fig11_semiconductor_apps.png]]
*Where sputtered films end up in devices: MgO tunnel barriers, Schottky/Ohmic contacts, TaN diffusion barriers.*

---

## Wrapping up (and why argon wins)

The $x^{4/3}$ sheath, $\gamma$, the $\mathbf{E}\times\mathbf{B}$ trap, Thompson's tail, self-correcting alloys, a $1\text{ nm}$ tunnel barrier: every piece comes from one choice, using momentum instead of heat.

The same math explains why argon is the default working gas (Ohring, 2002; Mattox, 2010). It's inert, so it doesn't contaminate the film ($\text{N}_2$ or $\text{O}_2$ only go in on purpose, for reactive sputtering). Its mass puts $\gamma$ near $1$ for the metals people use most ($0.96$ for $\text{Al}$, $0.95$ for $\text{Cu}$, vs $0.22$ for $\text{He}$). Its $15.76\text{ eV}$ ionisation energy is low enough to keep the glow lit. And it's cheap. Krypton and xenon do a bit better on heavy targets like tungsten or gold, but they cost far more, so in most fabs argon wins.

---

## References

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

_the long version of my FI5131 Material Elektronik (Prof. Mikrajuddin) group talk. if something here looks off, hit me up, always down for a chat._

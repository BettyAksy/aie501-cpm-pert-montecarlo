# -*- coding: utf-8 -*-
"""
BMS ECU yazilim projesi icin CPM, PERT ve Monte Carlo karsilastirmasi.
AIE 501 Yazilim Proje Yonetimi - Vize Bildirisi

Calistirma:  Windows: py bms_cizelge_analizi.py | macOS/Linux: python3 bms_cizelge_analizi.py
Gerekenler:  numpy, matplotlib (denendigi surumler: Python 3.15, NumPy 2.5, Matplotlib 3.11)
Ciktilar:    sonuclar.txt ve sekil PNG dosyalari (ayni klasore yazilir)
Bildirideki karsiliklari:
             Sekil 1 = sekil_1_ag.png         Sekil 2 = sekil_2_histogram.png
             Sekil 3 = sekil_3_s_egrisi.png   Sekil 4 = sekil_4_kritiklik.png
             Sekil 5 = sekil_6_maliyet.png
             sekil_5_duyarlilik.png'deki degerler bildiride Tablo IV olarak verilmistir.
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------
# 1) VAKA VERISI: aktiviteler, uc nokta tahminleri (is gunu), oncul
#    Kod: (aciklama, a=iyimser, m=en olasi, b=kotumser, [onculler])
# ---------------------------------------------------------------
AKTIVITELER = {
    "A": ("Sistem gereksinim analizi",        8, 10, 16, []),
    "B": ("Yazilim gereksinim analizi",       8, 12, 20, ["A"]),
    "C": ("Yazilim mimari tasarimi",         10, 14, 24, ["B"]),
    "D": ("Test senaryolarinin hazirlanmasi", 15, 20, 30, ["B"]),
    "E": ("Surucu katmani (hucre olcumu)",   15, 20, 35, ["C"]),
    "F": ("Uygulama yazilimi (SoC tahmini)", 18, 22, 38, ["C"]),
    "G": ("CAN haberlesme modulu",           14, 20, 34, ["C"]),
    "H": ("Yazilim entegrasyonu ve testi",   10, 14, 26, ["E", "F", "G"]),
    "I": ("Yazilim yeterlilik testi",         8, 12, 22, ["H", "D"]),
    "J": ("HIL sistem testi ve surum",        8, 10, 18, ["I"]),
}
SOZLESME_SURESI = 100      # is gunu (sozlesmedeki teslim suresi)
N = 10_000                 # Monte Carlo iterasyon sayisi
TOHUM = 2026               # sonuclarin tekrarlanabilir olmasi icin
KODLAR = list(AKTIVITELER)

# ---------------------------------------------------------------
# 2) CPM: ileri gecis (ES, EF) ve geri gecis (LS, LF), bolluk
# ---------------------------------------------------------------
def cpm(sureler):
    ES, EF = {}, {}
    for k in KODLAR:
        onculler = AKTIVITELER[k][4]
        ES[k] = max([EF[o] for o in onculler], default=0)
        EF[k] = ES[k] + sureler[k]
    T = max(EF.values())
    LS, LF = {}, {}
    for k in reversed(KODLAR):
        ardillar = [s for s in KODLAR if k in AKTIVITELER[s][4]]
        LF[k] = min([LS[s] for s in ardillar], default=T)
        LS[k] = LF[k] - sureler[k]
    bolluk = {k: LS[k] - ES[k] for k in KODLAR}
    return T, ES, EF, LS, LF, bolluk

def normal_dagilim_F(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

# ---------------------------------------------------------------
# 3) Monte Carlo: Beta-PERT veya ucgen dagilimdan ornekleme
# ---------------------------------------------------------------
def monte_carlo(rng, dagilim="beta", olcek=1.0):
    """olcek: belirsizlik carpani (a ve b, m etrafinda genisletilir)."""
    ornek = {}
    for k in KODLAR:
        _, a, m, b, _ = AKTIVITELER[k]
        a2, b2 = m - (m - a) * olcek, m + (b - m) * olcek
        if dagilim == "beta":
            alfa = 1 + 4 * (m - a2) / (b2 - a2)
            beta_ = 1 + 4 * (b2 - m) / (b2 - a2)
            ornek[k] = a2 + (b2 - a2) * rng.beta(alfa, beta_, N)
        else:
            ornek[k] = rng.triangular(a2, m, b2, N)
    EF = {}
    for k in KODLAR:
        onculler = AKTIVITELER[k][4]
        bas = np.max([EF[o] for o in onculler], axis=0) if onculler else np.zeros(N)
        EF[k] = bas + ornek[k]
    T = EF["J"]
    # Kritiklik indeksi: her iterasyonda geri gecisle bolluk=0 olan aktiviteler
    LS = {}
    for k in reversed(KODLAR):
        ardillar = [s for s in KODLAR if k in AKTIVITELER[s][4]]
        LF = np.min([LS[s] for s in ardillar], axis=0) if ardillar else T
        LS[k] = LF - ornek[k]
    kritiklik = {k: float(np.mean(np.isclose(LS[k], EF[k] - ornek[k]))) for k in KODLAR}
    return T, kritiklik

# ===============================================================
#                         HESAPLAMALAR
# ===============================================================
rng = np.random.default_rng(TOHUM)
Te = {k: (v[1] + 4 * v[2] + v[3]) / 6 for k, v in AKTIVITELER.items()}
sigma = {k: (v[3] - v[1]) / 6 for k, v in AKTIVITELER.items()}

T_cpm, *_, bolluk_cpm = cpm({k: v[2] for k, v in AKTIVITELER.items()})
T_pert, *_, bolluk_pert = cpm(Te)
kritik_yol = [k for k in KODLAR if abs(bolluk_pert[k]) < 1e-9]
sigma_yol = math.sqrt(sum(sigma[k] ** 2 for k in kritik_yol))

T_mc, kritiklik = monte_carlo(rng, "beta")
T_ucgen, _ = monte_carlo(np.random.default_rng(TOHUM), "ucgen")

def p(Tdizi, q):
    return float(np.percentile(Tdizi, q))

satirlar = []
yaz = satirlar.append
yaz("=== 1) PERT TABLOSU (is gunu) ===")
yaz(f"{'Kod':<4}{'Aktivite':<36}{'a':>4}{'m':>4}{'b':>4}{'Te':>8}{'sigma':>8}")
for k, (ad, a, m, b, _) in AKTIVITELER.items():
    yaz(f"{k:<4}{ad:<36}{a:>4}{m:>4}{b:>4}{Te[k]:>8.2f}{sigma[k]:>8.2f}")
yaz("")
yaz("=== 2) CPM / PERT SONUCLARI ===")
yaz(f"CPM (m sureleri) proje suresi     : {T_cpm:.1f} gun")
yaz(f"PERT beklenen proje suresi (Te)   : {T_pert:.2f} gun")
yaz(f"PERT kritik yol                   : {'-'.join(kritik_yol)}")
yaz(f"PERT kritik yol std. sapmasi      : {sigma_yol:.2f} gun")
yaz("PERT bolluklari (gun)             : " + ", ".join(f"{k}={bolluk_pert[k]:.2f}" for k in KODLAR))
for etiket, z in [("%68.3", 1), ("%95.4", 2), ("%99.7", 3)]:
    yaz(f"PERT {etiket} guven araligi         : [{T_pert - z*sigma_yol:.1f} , {T_pert + z*sigma_yol:.1f}] gun")
yaz(f"PERT P80 (normal yaklasim)        : {T_pert + 0.8416*sigma_yol:.1f} gun")
yaz("")
yaz(f"=== 3) MONTE CARLO (Beta-PERT, N={N}) ===")
yaz(f"Ortalama: {T_mc.mean():.1f} | Std: {T_mc.std():.2f} | P50: {p(T_mc,50):.1f} | "
    f"P80: {p(T_mc,80):.1f} | P95: {p(T_mc,95):.1f} gun")
yaz(f"Monte Carlo (ucgen dagilim)       : Ortalama {T_ucgen.mean():.1f} | P50 {p(T_ucgen,50):.1f} | P80 {p(T_ucgen,80):.1f}")
yaz("PERT araliklarinin Monte Carlo orneklerinde kapsama duzeyi:")
for nominal, z in [(68.3, 1), (95.4, 2), (99.7, 3)]:
    alt, ust = T_pert - z * sigma_yol, T_pert + z * sigma_yol
    kapsama = 100 * float(np.mean((T_mc >= alt) & (T_mc <= ust)))
    yaz(f"  %{nominal}: [{alt:.1f} , {ust:.1f}] gun -> MC kapsama %{kapsama:.2f} "
        f"(sapma {kapsama - nominal:+.2f} yuzde puan)")
yaz("")
yaz(f"=== 4) SOZLESME SURESI ({SOZLESME_SURESI} gun) ICINDE BITME OLASILIGI ===")
yaz(f"CPM   : {'%100 (deterministik)' if T_cpm <= SOZLESME_SURESI else '%0'}")
yaz(f"PERT  : %{100*normal_dagilim_F((SOZLESME_SURESI - T_pert)/sigma_yol):.1f}")
yaz(f"MC    : %{100*np.mean(T_mc <= SOZLESME_SURESI):.1f}")
yaz(f"MC    : CPM suresi ({T_cpm:.0f} gun) icinde biten iterasyon orani = %{100*np.mean(T_mc <= T_cpm):.1f}")
yaz(f"MC    : En kisa / en uzun proje suresi = {T_mc.min():.1f} / {T_mc.max():.1f} gun | carpiklik = {(((T_mc-T_mc.mean())/T_mc.std())**3).mean():.3f}")
yaz("")
yaz("=== 5) BIRLESME SAPMASI ===")
yaz(f"MC ortalamasi - PERT Te = {T_mc.mean() - T_pert:.2f} gun")
yaz("Kritiklik indeksi (aktivitenin kritik yolda bulundugu iterasyon orani):")
yaz("  " + ", ".join(f"{k}=%{100*kritiklik[k]:.1f}" for k in KODLAR))

# ---- Duyarlilik: belirsizlik buyudukce yontemler arasi fark ----
olcekler = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
duyarlilik = []
for s in olcekler:
    r = np.random.default_rng(TOHUM)
    Tm, _ = monte_carlo(r, "beta", s)
    te_s = {}
    sg_s = {}
    for k, (_, a, m, b, _) in AKTIVITELER.items():
        a2, b2 = m - (m - a) * s, m + (b - m) * s
        te_s[k] = (a2 + 4 * m + b2) / 6
        sg_s[k] = (b2 - a2) / 6
    Tp, *_, bl = cpm(te_s)
    duyarlilik.append((s, T_cpm, Tp, Tm.mean(), p(Tm, 80)))
yaz("")
yaz("=== 6) DUYARLILIK ANALIZI (belirsizlik olcegi) ===")
yaz(f"{'Olcek':>6}{'CPM':>8}{'PERT':>8}{'MC ort':>9}{'MC P80':>9}{'MC-PERT':>9}")
for s, c, pp, mm, p8 in duyarlilik:
    yaz(f"{s:>6.2f}{c:>8.1f}{pp:>8.1f}{mm:>9.1f}{p8:>9.1f}{mm-pp:>9.2f}")

# ---- En uygun taahhut suresi (teslim tarihi teklif modeli) ----
# Maliyet(d) = c_d * d + c_g * E[max(T - d, 0)]
# Turev = 0  =>  P(T <= d*) = 1 - c_d / c_g
c_g = 30_000   # TL / gecikme gunu (sozlesme gecikme cezasi, varsayim)
c_d = 6_000    # TL / taahhut edilen her ek gun (ihale rekabet kaybi, varsayim)
hedef = 1 - c_d / c_g
d_opt = p(T_mc, 100 * hedef)
d_aralik = np.arange(90, 126)
beklenen_maliyet = [c_d * d + c_g * np.mean(np.maximum(T_mc - d, 0)) for d in d_aralik]
yaz("")
yaz("=== 7) EN UYGUN TAAHHUT SURESI ===")
yaz(f"c_g = {c_g} TL/gun, c_d = {c_d} TL/gun  =>  hedef yuzdelik = 1 - c_d/c_g = %{100*hedef:.0f}")
yaz(f"En uygun taahhut suresi d* = {d_opt:.1f} gun")
for ad, d in [("CPM", T_cpm), ("PERT", T_pert), ("Sozlesme", SOZLESME_SURESI), ("Optimum", d_opt)]:
    mal = c_d * d + c_g * np.mean(np.maximum(T_mc - d, 0))
    yaz(f"  {ad:<9} d={d:6.1f} gun | beklenen gecikme cezasi = {c_g*np.mean(np.maximum(T_mc-d,0)):>10,.0f} TL"
        f" | toplam beklenen maliyet = {mal:>12,.0f} TL")
yaz("Farkli maliyet oranlarinda optimum yuzdelik ve sure:")
for oran in [0.05, 0.1, 0.2, 0.3, 0.5]:
    yaz(f"  c_d/c_g = {oran:.2f} -> P{100*(1-oran):.0f} = {p(T_mc, 100*(1-oran)):.1f} gun")

metin = "\n".join(satirlar)
print(metin)
with open("sonuclar.txt", "w", encoding="utf-8") as f:
    f.write(metin)

# ===============================================================
#                           SEKILLER
# ===============================================================
plt.rcParams.update({"font.size": 9, "figure.dpi": 150,
                     "font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

# Sekil 1: Faaliyet agi (oncul iliskileri) - tek sutun genisliginde okunur
konum = {"A": (0, 0), "B": (1, 0), "C": (2, 0), "D": (2, -1.9),
         "E": (3, 1), "F": (3, 0), "G": (3, -1),
         "H": (4, 0), "I": (5, 0), "J": (6, 0)}
kisa_ad = {"A": "Sistem\ngerek.", "B": "Yazılım\ngerek.", "C": "Mimari\ntasarım",
           "D": "Test\nsenaryo", "E": "Sürücü\nkatmanı", "F": "SoC\nuygul.",
           "G": "CAN\nmodülü", "H": "Entegr.\nve test", "I": "Doğru-\nlama", "J": "HIL /\nsürüm"}
gen, yuk = 0.82, 0.78
fig, ax = plt.subplots(figsize=(3.5, 2.0))
for k, (x, y) in konum.items():
    paralel = k in ("E", "F", "G")
    kritik = k in ("A", "B", "C", "F", "H", "I", "J")
    ax.add_patch(plt.Rectangle((x - gen / 2, y - yuk / 2), gen, yuk,
                               fc="#dbe8f5" if paralel else "white",
                               ec="#1f3a5f", lw=1.1 if kritik else 0.7))
    ax.text(x, y + 0.2, k, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1f3a5f")
    ax.text(x, y - 0.12, kisa_ad[k], ha="center", va="center", fontsize=6, linespacing=0.95, color="#1f3a5f")

def ok(noktalar):
    xs, ys = zip(*noktalar)
    ax.plot(xs[:-1], ys[:-1], color="#4a5568", lw=0.7)
    ax.annotate("", xy=noktalar[-1], xytext=noktalar[-2],
                arrowprops=dict(arrowstyle="-|>", color="#4a5568", lw=0.7,
                                shrinkA=0, shrinkB=0, mutation_scale=6))

g2 = gen / 2
for a, b in [("A", "B"), ("B", "C"), ("C", "F"), ("F", "H"), ("H", "I"), ("I", "J")]:
    ok([(konum[a][0] + g2, 0), (konum[b][0] - g2, 0)])
for k in ("E", "G"):                       # C -> E/G ve E/G -> H (dik acili)
    y = konum[k][1]
    ok([(2 + g2, 0), (2.5, 0), (2.5, y), (3 - g2, y)])
    ok([(3 + g2, y), (3.5, y), (3.5, 0), (4 - g2, 0)])
ok([(1, -yuk / 2), (1, -1.9), (2 - g2, -1.9)])          # B -> D
ok([(2 + g2, -1.9), (5, -1.9), (5, -yuk / 2)])          # D -> I
ax.set_xlim(-0.45, 6.45); ax.set_ylim(-2.35, 1.45)
ax.set_aspect("equal"); ax.axis("off")
fig.tight_layout(pad=0.1)
fig.savefig("sekil_1_ag.png", dpi=300); plt.close(fig)

# Sekil 2: Histogram
fig, ax = plt.subplots(figsize=(3.5, 3.0))
ax.hist(T_mc, bins=50, color="#9ec5e8", edgecolor="white")
for x, renk, et in [(T_cpm, "#555555", "CPM"), (T_pert, "#d9822b", "PERT"),
                    (p(T_mc, 80), "#2a7f62", "MC P80"), (SOZLESME_SURESI, "#c0392b", "Sözleşme")]:
    ax.axvline(x, color=renk, ls="--", lw=1.2, label=f"{et}: {x:.1f}")
ax.set_xlabel("Proje süresi (iş günü)")
ax.set_ylabel("Frekans")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig("sekil_2_histogram.png"); plt.close(fig)

# Sekil 3: S-egrisi (kumulatif olasilik)
fig, ax = plt.subplots(figsize=(3.5, 2.6))
x = np.sort(T_mc); y = np.arange(1, N + 1) / N
ax.plot(x, y, color="#1f5f99", label="Monte Carlo")
xs = np.linspace(x.min(), x.max(), 200)
ax.plot(xs, [normal_dagilim_F((v - T_pert) / sigma_yol) for v in xs], color="#d9822b", ls="--", label="PERT")
ax.axvline(SOZLESME_SURESI, color="#c0392b", ls=":", lw=1, label=f"Sözleşme süresi ({SOZLESME_SURESI} gün)")
ax.axhline(0.8, color="gray", ls=":", lw=0.8, label="%80 olasılık")
ax.set_xlabel("Proje süresi (iş günü)")
ax.set_ylabel("Kümülatif olasılık")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig("sekil_3_s_egrisi.png"); plt.close(fig)

# Sekil 4: Kritiklik indeksi
fig, ax = plt.subplots(figsize=(3.5, 2.4))
cubuklar = ax.bar(KODLAR, [100 * kritiklik[k] for k in KODLAR], color="#7f9fc4")
ax.bar_label(cubuklar, labels=[f"{100*kritiklik[k]:.1f}".replace(".", ",") for k in KODLAR], fontsize=6.5, padding=1)
ax.set_ylim(0, 112)
ax.set_ylabel("Kritiklik indeksi (%)")
ax.set_xlabel("Aktivite")
fig.tight_layout(); fig.savefig("sekil_4_kritiklik.png"); plt.close(fig)

# Sekil 5: Duyarlilik (grafik + altinda veri tablosu)
fig, (ax, axt) = plt.subplots(2, 1, figsize=(3.5, 4.3), gridspec_kw={"height_ratios": [2.3, 1]})
ol = [d[0] for d in duyarlilik]
ax.plot(ol, [d[1] for d in duyarlilik], "o-", color="#555555", ms=4, label="CPM")
ax.plot(ol, [d[2] for d in duyarlilik], "s-", color="#d9822b", ms=4, label="PERT")
ax.plot(ol, [d[3] for d in duyarlilik], "^-", color="#1f5f99", ms=4, label="MC ortalama")
ax.plot(ol, [d[4] for d in duyarlilik], "v--", color="#2a7f62", ms=4, label="MC P80")
ax.axhline(SOZLESME_SURESI, color="#c0392b", ls=":", lw=1, label="Sözleşme (100 gün)")
ax.set_xticks(ol)
ax.set_xticklabels([f"{x:.2f}".replace(".", ",") for x in ol], fontsize=7)
ax.set_xlabel("Belirsizlik ölçeği")
ax.set_ylabel("Proje süresi (iş günü)")
ax.legend(fontsize=6.5, loc="upper left", ncol=2, frameon=False)
ax.set_ylim(90, 132)
virgul = lambda v, n=1: f"{v:.{n}f}".replace(".", ",")
hucreler = [[virgul(d[1]) for d in duyarlilik],
            [virgul(d[2]) for d in duyarlilik],
            [virgul(d[3]) for d in duyarlilik],
            [virgul(d[4]) for d in duyarlilik],
            [virgul(d[3] - d[2], 2) for d in duyarlilik]]
axt.axis("off")
tablo = axt.table(cellText=hucreler,
                  rowLabels=["CPM", "PERT", "MC ort.", "MC P80", "MC − PERT"],
                  colLabels=[virgul(x, 2) for x in ol],
                  cellLoc="center", loc="center")
tablo.auto_set_font_size(False)
tablo.set_fontsize(6.5)
tablo.scale(1, 1.15)
for (r, c), hucre in tablo.get_celld().items():
    hucre.set_linewidth(0.4)
    if r == 0 or c == -1:
        hucre.set_text_props(fontweight="bold")
fig.tight_layout(h_pad=0.4)
fig.savefig("sekil_5_duyarlilik.png"); plt.close(fig)

# Sekil 6: Beklenen taahhut maliyeti ve P80 secimi
d_ince = np.linspace(90, 125, 701)
T_sirali = np.sort(T_mc)
maliyet_ince = [c_d * d + c_g * np.mean(np.maximum(T_sirali - d, 0)) for d in d_ince]
mal_opt = c_d * d_opt + c_g * np.mean(np.maximum(T_mc - d_opt, 0))
fig, ax = plt.subplots(figsize=(3.5, 3.0))
ax.plot(d_ince, np.array(maliyet_ince) / 1e3, color="#1f5f99", lw=1.6)
ax.axvline(SOZLESME_SURESI, color="#d9822b", ls="--", lw=1.1,
           label=f"Sözleşme süresi ({SOZLESME_SURESI} gün)")
ax.axvline(d_opt, color="#c0392b", ls=":", lw=1.4,
           label=f"P80 = d* ({virgul(d_opt)} gün)")
ax.plot(d_opt, mal_opt / 1e3, "o", color="#c0392b", ms=4)
ax.set_xlim(90, 125)
ax.set_xlabel("Taahhüt süresi d (iş günü)")
ax.set_ylabel("Beklenen toplam maliyet (bin TL)")
ax.grid(alpha=0.25, lw=0.5)
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig("sekil_6_maliyet.png"); plt.close(fig)

print("\nSekiller kaydedildi: sekil_1_ag.png ... sekil_6_maliyet.png")

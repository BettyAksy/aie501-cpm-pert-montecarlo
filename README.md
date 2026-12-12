# AIE 501 – CPM, PERT ve Monte Carlo Karşılaştırması

BMS ECU yazılım projesi senaryosu için CPM, klasik PERT ve Beta-PERT Monte Carlo simülasyonunun karşılaştırması.

## Gereksinimler
Python 3, NumPy, Matplotlib (denendiği sürümler: Python 3.15, NumPy 2.5, Matplotlib 3.11)

## Kurulum ve çalıştırma
Windows:

    py -m pip install numpy matplotlib
    py bms_cizelge_analizi.py

macOS / Linux:

    python3 -m pip install numpy matplotlib
    python3 bms_cizelge_analizi.py

## Çıktılar ve bildirideki karşılıkları
| Dosya | Bildiride |
|---|---|
| sonuclar.txt | Tüm sayısal sonuçlar |
| sekil_1_ag.png | Şekil 1 – Faaliyet ağı |
| sekil_2_histogram.png | Şekil 2 – Proje süresi dağılımı |
| sekil_3_s_egrisi.png | Şekil 3 – Kümülatif tamamlanma olasılıkları |
| sekil_4_kritiklik.png | Şekil 4 – Kritiklik indeksleri |
| sekil_6_maliyet.png | Şekil 5 – Taahhüt maliyeti ve P80 |
| sekil_5_duyarlilik.png | Değerleri Tablo IV'te verilmiştir |

## Tekrarlanabilirlik
Rastgele sayı tohumu 2026 olarak sabitlenmiştir; kod her çalıştırıldığında aynı sonuçları verir.

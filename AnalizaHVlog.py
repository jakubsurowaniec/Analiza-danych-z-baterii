import pandas as pd
import numpy as np
 
df = pd.read_csv("hv_log.csv")
 
# Napięcia ogniw: usunięcie glitchy i uzupełnienie braków
ogniwa = df.filter(regex=r"^V\d+$")
ogniwa = ogniwa.mask((ogniwa < 2.5) | (ogniwa > 4.3))
ogniwa = ogniwa.interpolate(limit_direction="both")
 
### Obliczanie najsłabszego ogniwa
# Wyznaczam, kiedy bolid zużywa moc, a kiedy rekuperuje
 
prad_poczas = df["current_A"].interpolate(limit_direction="both")
zuzywa_prad = prad_poczas.where(prad_poczas > 2)
rekuperacja_prad = prad_poczas.where(prad_poczas < -2)
spoczynek = prad_poczas.where((prad_poczas < 2) & (prad_poczas > -2))
 
print(f"{zuzywa_prad.count()} pomiarów zużywa prąd ({zuzywa_prad.count() * 0.1:.1f} s)")
print(f"{rekuperacja_prad.count()} pomiarów rekuperuje ({rekuperacja_prad.count() * 0.1:.1f} s)")
print(f"{spoczynek.count()} pomiarów spoczynku ({spoczynek.count() * 0.1:.1f} s)")
 
# --- 1. Jedna kolumna z nazwą fazy dla każdego wiersza ---
# Najpierw wygładzam prąd średnią kroczącą z 5 próbek (0,5 s), żeby szum
# przy progach nie tworzył setek bardzo krótkich odcinków.
prad_gladki = prad_poczas.rolling(5, center=True, min_periods=1).mean()
 
fazy = pd.DataFrame({"time_s": df["time_s"]})
fazy["faza"] = np.select(
    [prad_gladki < -2, prad_gladki <= 2, prad_gladki < 80],
    ["rekuperacja", "spoczynek", "jazda"],
    default="przyspieszanie",
)
 
# --- 2. Wykrycie momentów zmiany fazy i numeracja odcinków ---
zmiana = fazy["faza"] != fazy["faza"].shift()
fazy["odcinek"] = zmiana.cumsum()
 
# --- 3. Tabela odcinków: faza, początek, koniec, długość ---
odcinki = fazy.groupby("odcinek").agg(
    faza=("faza", "first"),
    start=("time_s", "first"),
    koniec=("time_s", "last"),
)
odcinki["dlugosc"] = odcinki["koniec"] - odcinki["start"] + 0.1
 
# Bardzo krótkie odcinki (np. 0,1 s „spoczynku”, gdy prąd tylko przechodzi
# przez zero między rekuperacją a jazdą) to nie są prawdziwe fazy: pomijam je.
odcinki = odcinki[odcinki["dlugosc"] >= 0.5].reset_index(drop=True)
 
print(f"\nLiczba odcinków: {len(odcinki)}")
print(odcinki.head(15).to_string())
 
print("\nŁączny czas w każdej fazie [s]:")
print(odcinki.groupby("faza")["dlugosc"].sum().round(1))
 
# --- 4. Porównanie sąsiednich faz (przejścia) ---
# Okno 0,5 s tuż przed zmianą i tuż po niej. W tak krótkim czasie
# stan naładowania prawie się nie zmienia, więc różnica napięć
# wynika głównie ze zmiany prądu: R = ΔU / ΔI.
okno = 0.5
wyniki = []
ladunki = []
 
for i in range(len(odcinki) - 1):
    przed = odcinki.iloc[i]
    po = odcinki.iloc[i + 1]
    t_zmiany = po["start"]
 
    w_przed = df["time_s"].between(t_zmiany - okno, t_zmiany - 0.1)
    w_po = df["time_s"].between(t_zmiany, t_zmiany + okno - 0.1)
 
    I_przed = prad_poczas[w_przed].mean()
    I_po = prad_poczas[w_po].mean()
    dI = I_po - I_przed
 
    # pomijam przejścia z małą zmianą prądu: tam szum psuje wynik
    if abs(dI) < 30:
        continue
 
    U_przed = ogniwa[w_przed].mean()   # 100 wartości, po jednej na ogniwo
    U_po = ogniwa[w_po].mean()
    R = (U_przed - U_po) / dI          # 100 rezystancji [Ω]
 
    # ładunek pobrany między środkami okien: sprawdzenie, że jest mały
    dQ = prad_poczas[w_przed | w_po].sum() * 0.1 / 3600   # [Ah]
 
    ladunki.append(abs(dQ))
    R.name = f"{przed['faza']} → {po['faza']} @ {t_zmiany:.1f} s"
    wyniki.append(R)
 
R_tabela = pd.DataFrame(wyniki)   # wiersze: przejścia, kolumny: ogniwa
print(f"\nUżytych przejść: {len(R_tabela)}")
print(f"Największy ładunek pobrany w oknach jednego przejścia: {max(ladunki):.4f} Ah")
 
R_srednie = R_tabela.mean() * 1000   # [mΩ]
print(f"\nŚrednia rezystancja ogniw: {R_srednie.mean():.2f} mΩ")
print("Ogniwa z największą rezystancją [mΩ]:")
print(R_srednie.nlargest(5).round(2))
 
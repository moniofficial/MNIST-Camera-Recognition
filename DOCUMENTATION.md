# Dokumentacja techniczna – cyfry z kamery

[Powrót do README](README.md)

Projekt nr 6 – Monika Bogdalska, AGH. Rozpoznawanie pojedynczych cyfr odręcznych (0–9) z kamery USB na komputerze. Finalne demo działa automatycznie, bez zapisu CSV. W repozytorium znajduje się również prototyp C++ przygotowany do HLS; nie został wdrożony na FPGA.

## Uruchomienie

W katalogu repozytorium (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo_live.py --camera 0
```

W systemie Linux/macOS odpowiednikiem `.\.venv\Scripts\python.exe` jest `.venv/bin/python`. Gotowe wagi `weights.npz` są w repozytorium; ponowne trenowanie nie jest potrzebne. Zalecane środowisko: Python 3.10/3.11.

Umieść jedną ciemną cyfrę na jasnym tle, w centralnym zielonym polu. Program wyświetla predykcję, status akceptacji, trzy najlepsze klasy, obraz 28 × 28, czas przetwarzania i FPS. `q` lub `Esc` kończy działanie. Opcjonalne parametry: `--camera 1`, `--roi 70`, `--flip-input`, `--confidence 0.75`, `--margin 0.20`, `--history 5`.

## Tor przetwarzania

Kamera → centralny ROI → skala szarości → opcjonalne CLAHE → rozmycie Gaussa → progowanie Otsu lub adaptacyjne → opcjonalne domknięcie → analiza obszarów spójnych → wycięcie cyfry → skalowanie z zachowaniem proporcji do maks. 20 × 20 → wyśrodkowanie na obrazie 28 × 28 → MLP → konsensus i stabilizacja → wynik.

MLP: 784 wejścia, 128 neuronów ReLU, 10 wyjść; 101 770 parametrów float32. Softmax jest obliczany w NumPy. Wersja live analizuje pięć wariantów przetwarzania, wymaga co najmniej trzech zgodnych lokalizacji (IoU względem wybranego obszaru ≥ 0,5), a akceptacja wymaga zgodności co najmniej 2/3 wariantów i stabilności historii.

## Pliki

| Plik | Rola |
|---|---|
| `demo_live.py` | Finalne demo bez CSV |
| `demo_auto_wynik.py` | Demo z dużym wynikiem i logowaniem |
| `demo_auto.py` | Wcześniejsze demo automatyczne z logowaniem |
| `demo_advanced.py` | Testy zdjęć/kamery z ręcznym etykietowaniem |
| `demo.py` | Bazowy preprocessing zgodny z wersją C++ |
| `train.py` | Trening MLP na MNIST |
| `weights.npz` | Gotowe wagi i biasy |
| `preprocess.cpp`, `tb.cpp` | Prototyp HLS i testbench C++ |
| `wyniki_auto.csv` | Historyczny log pomiarowy bez etykiet prawdziwych |

## Trening i testowanie

Opcjonalny trening w środowisku z TensorFlow (np. Python 3.11):

```bash
python -m pip install tensorflow
python train.py
```

Trening nadpisuje `weights.npz`; skrypt wypisuje dokładność na zbiorze testowym MNIST. Test bazowy C++:

```bash
g++ -std=c++17 preprocess.cpp tb.cpp -o test
./test
```

Test zdjęcia z etykietą: `python demo_advanced.py --image cyfra.jpg --csv wyniki_testowe.csv`. Naciśnij klawisz odpowiadający rzeczywistej cyfrze, a następnie `S`, aby zapisać próbkę. `Q` kończy program. Dla kamery można pominąć `--image`. W pliku `correct` odrzucenie wyniku również liczy się jako niepowodzenie.

## Wyniki i ograniczenia

Historyczny `wyniki_auto.csv`: 556 rekordów, mediana czasu przetwarzania 6,42 ms, średnia 7,96 ms, p95 15,57 ms, mediana raportowanego FPS 30,02. Zaakceptowano 25/556 rekordów (4,50%); to udział zaakceptowanych zapisów, nie dokładność. Log nie identyfikuje wersji skryptu ani prawdziwej klasy. Nie jest pomiarem końcowej wersji live. Czas dotyczy obliczeń, nie pełnego opóźnienia kamera → ekran. Brak zapisanej dokładności na MNIST i własnych zdjęciach.

## Wariant sprzętowy (plan)

`preprocess.cpp` przetwarza 320 × 240 pikseli RGB 0x00RRGGBB, wykorzystuje maskę 76 800 bajtów, globalny bounding box, skalowanie najbliższym sąsiadem i wyjście 784 bajty. Dyrektywy HLS opisują BRAM, potok II=1 (wartość docelowa) i interfejsy AXI master / AXI-Lite. Możliwa integracja na KV260: Vitis HLS, eksport IP, Vivado, dostęp PS do buforów DDR i rejestrów sterujących. To plan, nie zrealizowany pomiar sprzętowy. Nie ma raportu syntezy, bitstreamu ani pomiarów BRAM/LUT/DSP. Dalsza optymalizacja może objąć dwa przebiegi przez DDR, bufor linii, DMA lub przeniesienie MLP do PL; wymagają one implementacji i porównania z CPU.

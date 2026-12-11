# Cyfry z kamery – projekt ESL

## Uruchomienie na komputerze
Python 3.10/3.11: `pip install tensorflow numpy opencv-python`.
W katalogu projektu: `python train.py`, następnie `python demo.py --image cyfra.jpg` lub `python demo.py --camera 0`. Jedna ciemna cyfra na jasnym tle, bez innych obiektów. Próg można zmienić przez --threshold. Wagi powstają podczas treningu (MNIST pobierany przez Keras).

## FPGA (KV260, wariant bazowy)
Dodaj preprocess.cpp jako źródło Vitis HLS, tb.cpp jako testbench, top preprocess, układ xck26-sfvc784-2LV-c (zweryfikuj z płytką), zegar 10 ns. C simulation, synthesis, co-simulation, export IP. W Vivado dodaj Zynq UltraScale+ MPSoC, IP HLS, SmartConnect, reset i zegar. Podłącz porty m_axi do portu PS S_AXI_HP/HPC, AXI-Lite do PS M_AXI_HPM. Wygeneruj bitstream i HWH. Ten wariant używa master AXI zamiast osobnego AXI DMA. Na PYNQ zaalokuj bufory uint32 (76800) i uint8 (784), zapakuj BGR do 0xRRGGBB, flush, wpisz adresy fizyczne i threshold przez register_map, uruchom AP_START, poczekaj na AP_DONE z limitem czasu, invalidate wyjście. Użyj klasyfikatora NumPy z demo.py. Nazwy rejestrów sprawdź w HWH. Integracja nie została wykonana na sprzęcie.

## Testy i pomiary
C++: `g++ -std=c++17 preprocess.cpp tb.cpp -o test && ./test`. Porównaj tablice 784 bajtów z Pythonem dla tych samych obrazów. Zbierz 10 zdjęć każdej cyfry; zapisz etykiety, predykcje, czas, dokładność. MNIST test raportuje train.py (bez dodatkowego progowania). Zmierz 100 klatek po rozgrzaniu, FPS=N/czas, medianę i p95 opóźnienia; czas od odczytu nie obejmuje ekspozycji kamery. BRAM/LUT/DSP z raportu syntezy. Wariant rozszerzony: pierwszy przebieg wyznacza bbox, drugi odczytuje DDR i skaluje bez pełnej maski BRAM; pojedynczy bufor linii nie wystarcza do globalnego bbox w jednym przebiegu. Przeniesienie MLP do PL i DMA są dalszymi etapami, nie gotowymi implementacjami.

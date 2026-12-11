# Cyfry z kamery – rozpoznawanie cyfr MNIST

**Embedded Systems Lab – projekt nr 6**  
Autor: Monika Bogdalska

## Cel projektu

Celem projektu jest rozpoznawanie pojedynczych cyfr odręcznych z obrazu kamery w czasie rzeczywistym. Do przetwarzania obrazu wykorzystano bibliotekę OpenCV, a do klasyfikacji sieć neuronową MLP o architekturze 784–128–10, wytrenowaną na zbiorze MNIST.

## Uruchomienie

Instalacja bibliotek:

```bash
pip install -r requirements.txt
```

Uruchomienie programu:

```bash
python demo_live.py --camera 0
```

Program korzysta z gotowych wag zapisanych w pliku `weights.npz`. Należy umieścić pojedynczą ciemną cyfrę na jasnym tle w obszarze zaznaczonym na zielono. Klawisz `q` lub `Esc` kończy działanie programu.

## Działanie programu

1. Pobranie obrazu z kamery.
2. Wyznaczenie obszaru ROI.
3. Konwersja do skali szarości i progowanie.
4. Wykrycie i wycięcie cyfry.
5. Skalowanie i wyśrodkowanie na obrazie 28 × 28 pikseli.
6. Klasyfikacja i stabilizacja wyniku.
7. Wyświetlenie rozpoznanej cyfry, pewności predykcji oraz FPS.

## Wykorzystane technologie

- Python, OpenCV, NumPy
- TensorFlow/Keras – trening sieci
- C++ – prototyp przetwarzania wstępnego pod Vitis HLS

## Wyniki

We wcześniejszych testach (plik `wyniki_auto.csv`) uzyskano medianę 30,02 FPS oraz średni czas przetwarzania 7,96 ms. Pomiary nie dotyczą jednoznacznie finalnej wersji programu. Nie wyznaczono dokładności klasyfikacji na podstawie tych danych.

Przygotowano również kod przetwarzania wstępnego w C++ pod implementację w Vitis HLS. Ostatecznie demonstrator zrealizowano programowo, bez uruchomienia na FPGA.

## Dokumentacja

- [Szczegółowa dokumentacja projektu](DOCUMENTATION.md)
- [Raport techniczny](raport_techniczny.pdf)

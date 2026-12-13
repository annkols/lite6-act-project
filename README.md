# Lite6 + ACT: manipulacja trzema klockami

Symulowane ramię UFactory Lite6 przenosi kolorowe klocki na odpowiadające im pola i wraca do pozycji początkowej. Pozycje początkowe oraz cele są losowane niezależnie w ograniczonych obszarach roboczych. Chwytanie wykorzystuje kontakt i tarcie MuJoCo, bez przyklejania lub teleportowania klocków.

## Aktualny stan

- Demonstrator oparty na kinematyce odwrotnej wykonuje pełne zadanie; pierwotną wersję sprawdzono na 20 ustawieniach.
- Zebrano 200 udanych demonstracji, łącznie 494 000 klatek przy 50 Hz, z dwóch kamer RGB 256 x 256 (układ kamer v1: `front` + odległy `top`).
- ACT z LeRobot 0.6.1 wytrenowano z następującymi ustawieniami: 30 000 aktualizacji, batch 16, 10% epizodów odłożono do walidacji. Końcowy błąd walidacyjny: 0.0752. Przy ~494k klatkach i batch 16 to tylko ~1 epoka; LeRobot zaleca 5–10 epok (wzór poniżej).
- Od `scene_version` `single-cube-v2-cams`: kamery `front` + `side` (bez `top`), bliżej obszaru roboczego, FOV ciaśniejszy, zapis 384×384.
- Aktualnie `scene_version` `two-cube-v2-fov`: dwa klocki (czerwony, niebieski), ciaśniejsze zakresy start/cel + odrzucanie layoutów poza FOV obu kamer, losowa kolejność kolorów w demonstracjach. Wymaga nowego datasetu i treningu.
- Wytrenowany model ładuje się lokalnie bez internetu, ale w dotychczasowych testach zamkniętej pętli NIE podniósł klocków i NIE wykonał zadania. Projekt wymaga dalszych prac; wynik loss nie jest skutecznością wykonania.
- `demo.py` to zaprogramowany ekspert, a `rollout.py` to rzeczywiste sterowanie z sieci. Nie należy ich utożsamiać.

## Wymagania i instalacja

Python 3.12, Git i [uv](https://docs.astral.sh/uv/). Uruchamiaj komendy w katalogu repozytorium. Projekt ma własny `uv.lock` i nie wymaga plików nadrzędnych.

```powershell
uv sync --locked
uv run python scripts/fetch_robot.py
```

Instalacja i pobranie modelu wymagają internetu. `fetch_robot.py` pobiera wyłącznie model Lite6 z konkretnego commitu Menagerie zapisanego w `configs/robot_source.json`. Działa na Windows i Linux, bez skryptów Bash. Oryginalny model, jego siatki i licencja trafiają do ignorowanego `assets/menagerie`.

## Szybki start: scena i demonstrator

```powershell
uv run python scripts/view_scene.py --seed 0
uv run python scripts/demo.py --seed 0
```

Zamknij okno pierwszego programu przed uruchomieniem drugiego. Test bez okna:

```powershell
uv run python scripts/demo.py --seed 0 --headless
```

`SUCCESS=True` dotyczy demonstratora i jego warunków sukcesu, nie sieci ACT. Ten sam seed i ta sama konfiguracja odtwarzają ten sam początkowy układ. Boczne panele MuJoCo są ukryte z powodu problemów renderowania na niektórych sterownikach AMD; nie są potrzebne do sterowania skryptowego.

## Gdzie zmieniać zadanie

Podstawowe ustawienia są w **`configs/task.json`**:

| Pole | Znaczenie |
| --- | --- |
| `objects` | Nazwy i kolory klocków; liczba wpisów określa liczbę klocków |
| `starts.x`, `starts.y` | Obszar losowania startów w metrach |
| `targets.x`, `targets.y` | Obszar niezależnego losowania celów |
| `min_distance` | Minimalny odstęp między środkami obiektów lub celów |
| `cube_half_size` | Połowa długości boku klocka, nie cały bok |
| `target_half_size` | Połowa boku pola docelowego |
| `home` | Sześć kątów pozycji początkowej, w radianach |
| `motion` | Wysokości chwytania, odkładania, przenoszenia i powrotu |
| `success` | Tolerancje pozycji i wymagane podniesienie |
| `description` | Tekst zadania w danych, bez wpływu na trajektorie |
| `scene_version` | Identyfikator wersji zadania do kontroli wznowienia danych |

Przykładowy przebieg zmiany: zmodyfikuj zakresy losowania, nadaj nową wartość `scene_version`, sprawdź kilka seedów demonstratora bez nagrywania, nagraj nowy dataset pod nową nazwą i wytrenuj nowy model.

Zmiana liczby obiektów jest współdzielona przez scenę, demonstrator i ocenę. Liczba wyjść robota pozostaje 7 (6 osi + chwytak), ale model nadal wymaga nowych demonstracji. Budowanie wieży wymaga również zmiany logiki w `demo.py`, wysokości odkładania i kryteriów sukcesu; obecny konfigurator nie implementuje automatycznie nowego typu zadania.

Wąski chwytak ma niewielkie rozwarcie. Obecne klocki mają bok 12 mm. Zwiększenie rozmiaru bez zmiany modelu chwytaka może uniemożliwić chwyt. Dowolny nowy zakres położeń trzeba sprawdzić pod kątem zasięgu IK, kolizji i widoczności kamer.

Pozostały kod:

- `scripts/view_scene.py`: budowa MJCF, kamery i fizyka.
- `scripts/demo.py`: IK, trajektorie i sprawdzanie sukcesu.
- `scripts/record.py`: zapis obserwacji i akcji do LeRobot.
- `scripts/rollout.py`: wyłącznie wyuczone akcje ACT, bez IK lub pozycji klocków na wejściu polityki; współrzędne obiektów służą tylko do oceny.
- `scripts/train.py`: uruchamianie treningu ACT.
- `configs/training.json`: domyślne parametry treningu.

Zmiana samego tekstu `description` nie zmieni sterowania. Zmiana zadania nie aktualizuje wag wcześniej wytrenowanego modelu. Nie dopisuj nowej wersji zadania do starego datasetu.

## Dane i model na Hugging Face

Przykładowe artefakty autora są prywatne:

- Dataset: [annkols/lite6-random-targets-200](https://huggingface.co/datasets/annkols/lite6-random-targets-200)
- ACT: [annkols/act-lite6-random-targets](https://huggingface.co/annkols/act-lite6-random-targets)

Logowanie, jeśli potrzebne:

```powershell
uv run python -c "from huggingface_hub import login; login()"
```

### Nowe nagrania

Najpierw jedna próba, bez wysyłki:

```powershell
uv run python scripts/record.py --repo-id TWOJ_LOGIN/lite6-test --episodes 1
```

Potem właściwy zbiór, np. 200 pełnych udanych epizodów, z wysyłką prywatną:

```powershell
uv run python scripts/record.py --repo-id TWOJ_LOGIN/lite6-nowe-zadanie --episodes 200 --push
```

Nieudane próby są odrzucane. Limit prób w jednym uruchomieniu wynosi trzykrotność żądanej liczby epizodów. Nie uruchamiaj jednocześnie kilku nagrywań w tym samym katalogu, bo scena jest generowana do wspólnych plików.

### Odtwarzanie zapisanych epizodów

```powershell
uv run python scripts/watch_episode.py --episode 0
```

## Lokalny model ACT

Po pobraniu modelu i Menagerie:

```powershell
uv run python scripts/rollout.py --seed 1000
```

Inny checkpoint lub konfiguracja wykonania:

```powershell
uv run python scripts/rollout.py --model models/MOJ_MODEL --seed 1001 --action-steps 100
uv run python scripts/rollout.py --seed 1000 --headless
```

Program ładuje zapisane wagi oraz preprocessory i wymusza pracę offline. Nie pobiera ponownie wag ImageNet. Lokalnie korzysta z CPU. Wyniki zapisuje w `outputs/eval` i nie zastępuje niepowodzenia ruchem zaprogramowanego eksperta. Wagi wytrenowane z domyślną sceną należy oceniać z tą samą wersją sceny i kamer.

Obserwacja: dwa obrazy (`front`, `side`) i 7 liczb stanu. Akcja: 6 zadanych pozycji przegubów i sygnał siłowy chwytaka. Jednostki stanu ramienia to radiany, otwarcie chwytaka jest w zakresie 0..1. ACT przewiduje 100 akcji (2 s przy 50 Hz), a `--action-steps` steruje częstotliwością ponownej obserwacji.

Kamery są zdefiniowane w `scripts/view_scene.py`. Klocek ma bok 12 mm (nie da się go powiększyć bez zmiany chwytaka), więc zbliżenie kamer i ciaśniejszy FOV są głównym sposobem na więcej pikseli obiektu. Widok `side` patrzy z +x na stół; zastąpił stary `top`, który w krytycznych momentach zasłaniało ramię.

## Trening ACT

Skrypt `scripts/train.py` uruchamia trening w bieżącym środowisku Python. Nie instaluje dodatkowego środowiska i domyślnie nie wysyła modelu do zewnętrznych usług. Obsługuje CPU lub CUDA, jeśli zainstalowana wersja PyTorch i sterownik udostępniają GPU.

Ustawienia domyślne są w `configs/training.json`: ACT z ResNet-18, batch 16, learning rate 1e-5, AdamW, 99 000 kroków (~5 epok przy ~150 epizodach × ~2100 klatkach ≈ 315k klatek), checkpoint co 10 000 kroków i 10% epizodów odłożonych do walidacji.

LeRobot (dokumentacja [Compute & Hardware Guide](https://huggingface.co/docs/lerobot/hardware_guide) oraz [AGENT_GUIDE](https://github.com/huggingface/lerobot/blob/main/AGENT_GUIDE.md)) zaleca myśleć epokami, nie surowymi krokami. Typowo **5–10 epok** nad datasetem. Przeliczenie na `--steps`:

```text
total_frames    = suma klatek we wszystkich epizodach
steps_per_epoch = ceil(total_frames / (num_gpus × batch_size))
total_steps     = epochs × steps_per_epoch
```

Przykład dla 200 epizodów × ~2470 klatek ≈ 494 000 klatek, batch 16, 1 GPU: jedna epoka ≈ 30 875 kroków; 5 epok ≈ 154 375; 10 epok ≈ 308 750.

# Lite6 + ACT: jeden klocek w szerokim obszarze i stały cel

Symulowane ramię UFactory Lite6 podnosi jeden czerwony klocek, odkłada go na jedno stałe zielone pole i wraca do pozycji początkowej. Start klocka jest losowany jednostajnie w dopuszczalnej części obszaru x=0.16..0.34 m, y=-0.24..0.24 m. Odległość od podstawy musi wynosić 0.20..0.36 m, a od środka stałego celu co najmniej 0.065 m. To obszar roboczy przed ramieniem, nie cała nieskończona podłoga. Cel pozostaje w punkcie (0.26, 0.12) m.

## Aktualny stan tej gałęzi

- Gałąź `single-cube-wide-workspace` rozszerza losowanie startu. Demonstrator wykonał 40/40 pełnych prób dla seedów 0..39; jest to test eksperta, a nie skuteczności nowej sieci.
- Obserwacja zawiera trzy kamery RGB 512 x 512: `front`, `top` oraz `close`. Kadry obejmują nowy obszar pracy; kamera `top` patrzy z góry pod kątem, aby ramię nie zasłaniało całego pola.
- Docelowy zbiór to 150 udanych pełnych epizodów. Samo przygotowanie kodu nie rozpoczyna zbierania danych.
- Nowy model nie został jeszcze wytrenowany. Dotychczasowe wagi dla małego obszaru nie są modelem wytrenowanym dla tej konfiguracji i nowych kamer.
- Trening ma objąć co najmniej 10 pełnych przejść po części treningowej. Liczba kroków jest wyliczana z rzeczywistych długości zapisanych epizodów.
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
| `targets.mode`, `targets.positions` | Tryb `fixed` i stałe współrzędne pola |
| `cameras` | Nazwy, położenia i kierunki patrzenia trzech kamer |
| `recording` | 150 epizodów, 50 Hz, 512 x 512 i osobna nazwa datasetu |
| `min_distance` | Minimalny odstęp między środkami obiektów lub celów |
| `cube_half_size` | Połowa długości boku klocka, nie cały bok |
| `target_half_size` | Połowa boku pola docelowego |
| `home` | Sześć kątów pozycji początkowej, w radianach |
| `motion` | Wysokości chwytania, odkładania, przenoszenia i powrotu |
| `success` | Tolerancje pozycji i wymagane podniesienie |
| `description` | Tekst zadania w danych, bez wpływu na trajektorie |
| `scene_version` | Identyfikator wersji zadania do kontroli wznowienia danych |

Przykładowy przebieg zmiany: zmodyfikuj scenę, nadaj nową wartość `scene_version`, sprawdź kilka seedów demonstratora bez nagrywania, nagraj nowy dataset pod nową nazwą i wytrenuj nowy model. Nagrywanie zapisuje także skrót całej konfiguracji; wznowienie nie połączy danych o różnych kamerach lub parametrach zadania.

Zmiana liczby obiektów jest współdzielona przez scenę, demonstrator i ocenę. Liczba wyjść robota pozostaje 7 (6 osi + chwytak), ale model nadal wymaga nowych demonstracji. Budowanie wieży wymaga również zmiany logiki w `demo.py`, wysokości odkładania i kryteriów sukcesu; obecny konfigurator nie implementuje automatycznie nowego typu zadania.

Wąski chwytak ma niewielkie rozwarcie. Obecne klocki mają bok 12 mm. Zwiększenie rozmiaru bez zmiany modelu chwytaka może uniemożliwić chwyt. Dowolny nowy zakres położeń trzeba sprawdzić pod kątem zasięgu IK, kolizji i widoczności kamer.

Pozostały kod:

- `scripts/workspace.py`: losowanie i wykluczenia obszaru startowego.
- `scripts/view_scene.py`: budowa MJCF, kamery i fizyka.
- `scripts/evaluate.py`: ocena sieci dla ustalonej listy nowych seedów, raport JSON/CSV i logi.
- `scripts/demo.py`: IK, trajektorie i sprawdzanie sukcesu.
- `scripts/record.py`: zapis obserwacji i akcji do LeRobot.
- `scripts/rollout.py`: wyłącznie wyuczone akcje ACT, bez IK lub pozycji klocków na wejściu polityki; współrzędne obiektów służą tylko do oceny.
- `scripts/train.py`: uruchamianie treningu ACT.
- `configs/training.json`: domyślne parametry treningu.

Zmiana samego tekstu `description` nie zmieni sterowania. Zmiana zadania nie aktualizuje wag wcześniej wytrenowanego modelu. Nie dopisuj nowej wersji zadania do starego datasetu.

## Dane i model na Hugging Face

Planowane nazwy dla tej gałęzi (oddzielne od wcześniejszej wersji):

- Dataset: `annkols/lite6-single-cube-wide-512-150`.
- Model po przyszłym treningu: `annkols/act-lite6-single-cube-wide-512`.

Są to nazwy docelowe, nie potwierdzenie istnienia gotowego zbioru lub nowego modelu. Pliki nie są wysyłane bez jawnego parametru `--push`.

Logowanie, jeśli potrzebne:

```powershell
uv run python -c "from huggingface_hub import login; login()"
```

### Nowe nagrania

Sprawdzenie ustawień bez tworzenia datasetu i bez nagrywania:

```powershell
uv run python scripts/record.py --dry-run
```

Po obejrzeniu demonstratora rozpoczęcie zbierania 150 epizodów lokalnie:

```powershell
uv run python scripts/record.py
```

Wariant z wysyłką prywatną po zakończeniu (uruchamiać tylko przy świadomym zamiarze wysłania danych):

```powershell
uv run python scripts/record.py --repo-id annkols/lite6-single-cube-wide-512-150 --episodes 150 --push
```

Wznowienie przerwanego zbierania do łącznej liczby 150:

```powershell
uv run python scripts/record.py --resume
```

Po zapisie plik `training_plan.json` zawiera liczbę przykładów treningowych, epizodów walidacyjnych i minimalną liczbę kroków dla 10 epok.

Nieudane próby są odrzucane. Limit prób w jednym uruchomieniu wynosi trzykrotność żądanej liczby epizodów. Nie uruchamiaj jednocześnie kilku nagrywań w tym samym katalogu, bo scena jest generowana do wspólnych plików.

### Odtwarzanie zapisanych epizodów

```powershell
uv run python scripts/watch_episode.py --episode 0
```

## Lokalny model ACT

Dopiero po nowym treningu i pobraniu zgodnego modelu (trzy kamery):

```powershell
uv run python scripts/rollout.py --seed 1000
```

Inny checkpoint lub konfiguracja wykonania:

```powershell
uv run python scripts/rollout.py --model models/MOJ_MODEL --seed 1001 --action-steps 100
uv run python scripts/rollout.py --seed 1000 --headless
```

Program ładuje zapisane wagi oraz preprocessory i wymusza pracę offline. Nie pobiera ponownie wag ImageNet. Lokalnie korzysta z CPU. Wyniki zapisuje w `outputs/eval` i nie zastępuje niepowodzenia ruchem zaprogramowanego eksperta. Wagi wytrenowane z domyślną sceną należy oceniać z tą samą wersją sceny i kamer.

Obserwacja: trzy obrazy i 7 liczb stanu. Akcja: 6 zadanych pozycji przegubów i sygnał siłowy chwytaka. Jednostki stanu ramienia to radiany, otwarcie chwytaka jest w zakresie 0..1. ACT przewiduje 100 akcji (2 s przy 50 Hz), a `--action-steps` steruje częstotliwością ponownej obserwacji.

## Trening ACT

Skrypt `scripts/train.py` uruchamia trening w bieżącym środowisku Python. Nie instaluje dodatkowego środowiska i domyślnie nie wysyła modelu do zewnętrznych usług. Obsługuje CPU lub CUDA, jeśli zainstalowana wersja PyTorch i sterownik udostępniają GPU.

Ustawienia domyślne są w `configs/training.json`: ACT z ResNet-18, batch 16, learning rate 1e-5, AdamW, minimum 10 epok i 20% epizodów odłożonych do walidacji. Skrypt liczy długości epizodów i stosuje ten sam podział co LeRobot 0.6.1: ostatnie `ceil(N * eval_split)` epizodów każdego zadania są walidacyjne.

Dla jednego procesu treningowego:

```text
kroki_na_epokę = ceil(liczba_klatek_treningowych / batch_size)
minimalne_kroki = ceil(min_epochs * kroki_na_epokę)
```

Przykład: jeśli 150 epizodów ma po 1054 klatki, 120 epizodów treningowych daje 126 480 klatek. Przy batch 16 jedna epoka to 7905 kroków, więc 10 epok wymaga co najmniej 79 050 kroków. Domyślne 80 000 kroków odpowiada około 10.12 epoki. Rzeczywisty plan powstaje dopiero z zapisanego zbioru.

Po zakończeniu nagrywania można sprawdzić plan bez treningu:

```powershell
uv run python scripts/training_plan.py
uv run python scripts/train.py --print-command
```

Trening (osobny późniejszy etap):

```powershell
uv run python scripts/train.py --device cuda
```

Program wymaga lokalnych metadanych zbioru. Na innym komputerze pobierz najpierw dataset. `--steps` może zwiększyć liczbę aktualizacji, ale wartość mniejsza niż minimum dla 10 epok zostanie odrzucona. Modyfikacja `--batch-size` powoduje ponowne przeliczenie wymaganych kroków. Wznowienie wymaga kompletnego stanu treningowego i tego samego datasetu oraz batch size.

Wagi, nagrania, wygenerowane sceny i wyniki testów są poza Gitem. Wcześniejsze datasety i wagi pozostają w osobnych katalogach. Lokalne niezatwierdzone zmiany przechodzą pomiędzy gałęziami, jeśli Git na to pozwala; sama zmiana gałęzi nie jest kopią roboczych plików. Żaden skrypt nie publikuje zmian w repozytorium Git.

## Ocena nowego modelu

Po osobnym treningu i pobraniu nowych wag:

```powershell
uv run python scripts/evaluate.py --episodes 20 --start-seed 2000
```

20/20 oznacza wynik skończonego testu w tej dystrybucji, nie gwarancję 100% dla dowolnych pozycji. Nie zmieniaj obszaru po nagraniu danych bez zebrania nowych demonstracji.

## Wariant obrazów 512×512

Aktualna konfiguracja ma identyfikator `single-cube-wide-workspace-512-v2`. Zmieniono tylko kamery, rozdzielczość i nazwy nowego eksperymentu; obszar startowy, fizyka i stały cel pozostają takie same. Nagrania i wagi 256×256 pozostają oddzielne. Nowe wagi nie zostały jeszcze wytrenowane.

Podgląd i pomiar widoczności na siatce startów:

```powershell
uv run python scripts/preview_cameras.py
```

W sprawdzonych 97 pozycjach przy HOME klocek był widoczny w każdej kamerze. Dla seeda 200 szerokości wyniosły 16, 11 i 10 pikseli. To nie gwarantuje widoczności przez cały ruch ani powodzenia przyszłego modelu.

Do odtwarzania poprzedniego modelu z jego właściwymi kamerami:

```powershell
uv run python scripts/rollout.py --model models/act-lite6-single-cube-wide --task-config configs/task-wide-256.json --seed 200
```

Zmiany rozdzielczości nie można zastosować jako ulepszenia istniejących wag bez nowego treningu. Nie zmieniaj konfiguracji podczas nagrywania.

## Eksperyment krótszej sekwencji ACT

`configs/training-chunk25.json` przewiduje 25 akcji i wykonuje 25 przed kolejną obserwacją (0.5 s przy 50 Hz). Wariant bazowy `configs/training.json` pozostaje przy 100/100. Dane 512×512, podział 120/30 epizodów, seed 1000, batch 16 i 80 000 kroków są takie same. Checkpointy wariantu chunk25 zapisują się co 20 000 kroków, aby ograniczyć miejsce na dysku (przerwanie może utracić do 20 000 kroków pracy). Uczenie zaczyna się od nowa, z własnym katalogiem wyników; nie wznawiaj tego wariantu ze stanu modelu chunk100.

```powershell
uv run python scripts/train.py --config configs/training-chunk25.json --print-command
```

Domyślnie model zostaje lokalnie. Późniejsze uruchomienie pobranych wag:

```powershell
uv run python scripts/rollout.py --model models/act-lite6-single-cube-wide-512-chunk25 --seed 200
uv run python scripts/evaluate.py --model models/act-lite6-single-cube-wide-512-chunk25 --episodes 20 --start-seed 2000
```

Oba skrypty odczytują domyślną liczbę wykonywanych akcji z checkpointu. Wartość większa niż horyzont modelu jest odrzucana. Wynik skuteczności wymaga dopiero pomiaru; przygotowanie konfiguracji nie jest treningiem ani dowodem poprawy.

## Test korekty podejścia eksperta

Opcjonalny tryb `--approach-offset-mm DX DY` w `demo.py` zbliża otwarty chwytak do pozycji przesuniętej o maksymalnie 8 mm, zatrzymuje go na wysokości 4 cm, koryguje XY nad klockiem i dopiero opuszcza oraz zamyka palce. To demonstracja korekty przed kontaktem, a nie odzyskiwanie nieudanego chwytu ani działanie sieci. Ekspert korzysta ze współrzędnych symulatora.

```powershell
uv run python scripts/demo.py --seed 200 --approach-offset-mm 7 0
uv run python scripts/check_corrections.py --episodes 20 --start-seed 200
```

W sprawdzonych 20 próbach (seedy 200..219) wszystkie zakończyły się sukcesem eksperta; błąd XY przy rozpoczęciu zamykania wynosił 1.58..2.33 mm. Testy nie tworzą datasetu. `record.py` nadal używa zwykłego demonstratora; nie nagrywa automatycznie nowego wariantu korekt.

## Nagrania mieszane: zwykłe podejścia i korekty

Na gałęzi `single-cube-approach-correction-mix` domyślne nagrywanie zbiera 150 udanych epizodów: parzyste indeksy są zwykłe (75), nieparzyste zawierają korektę podejścia 3–8 mm (75). Nieudana próba nie zmienia zaplanowanego typu następnego udanego epizodu. Korekta odbywa się przed kontaktem; dane nie obejmują odzyskiwania klocka po nieudanym chwycie.

```powershell
uv run python scripts/record.py --dry-run
uv run python scripts/record.py --repo-id annkols/lite6-approach-correction-mix-512-150 --episodes 150 --push
```

Wznowienie korzysta z tego samego polecenia z dopisanym `--resume`. Nie zmieniaj konfiguracji podczas zbierania. `collection.json` przechowuje `demonstration_type` i `approach_offset_mm` dla każdej próby i zapisanego epizodu. Jedna wspólna instrukcja zadania nie ujawnia sieci typu demonstratora. Przy podziale ostatnich 30 epizodów do walidacji część treningowa zawiera 60 zwykłych i 60 korekt, a walidacyjna 15+15.

Domyślny nowy model: `annkols/act-lite6-approach-correction-mix-512-chunk25`, chunk25, batch16, minimum10 epok, bazowo85 000 kroków. Skrypt przelicza minimum z rzeczywistych długości epizodów i wybiera większą wartość. Ten wariant wymaga osobnego treningu. Wcześniejsza scena 512 jest zachowana w `configs/task-wide-512-before-mix.json`, a jej konfiguracja treningowa w `configs/training-before-mix.json`.

## Diagnostyczny test zapamiętania jednej demonstracji

Gałąź `single-episode-learning-check`: `configs/single-episode-check.json` wybiera wyłącznie epizod 0 (seed 0, zwykłe podejście) z istniejącego datasetu mieszanego, bez walidacji. ACT chunk25, batch8, 5000 kroków; około 38 przejść po 1054 klatkach. To sprawdzenie odtworzenia znanego przykładu, nie generalizacji. Wynik należy oceniać w tej samej scenie dla seeda 0.

```powershell
uv run python scripts/train_single_episode.py --print-command
```

Wariant ma osobny katalog `act-lite6-single-episode-check`, nie wysyła wag i nie modyfikuje innych modeli. Po treningu uruchom pobrane wagi przez `rollout.py --model models/act-lite6-single-episode-check --seed 0`. Nie traktuj ewentualnego sukcesu na tej jednej pozycji jako skuteczności dla całego obszaru.

### Pokrycie pojedynczej demonstracji po 5000 kroków

Pomiar na poprawnych stanach referencyjnych wykazał około 1–3 stopnie błędu akcji ramienia w próbkowanych sekwencjach. Sprawdzamy kontynuację tej samej próby do łącznie 20 000 kroków, zamiast nowego pełnego datasetu. Konfiguracja diagnostyczna została odpowiednio uaktualniona. To nadal test zapamiętania jednej pozycji; nie dowód generalizacji. Wznowienie przez `train_single_episode.py --resume` wymaga pełnego checkpointu ze stanem optymalizatora, a nie samych wag.

## Próba akcji kartezjańskich

Gałąź `cartesian-action-check` zawiera kontroler `scripts/cartesian_control.py`: 4 wyjścia oznaczają X, Y, Z punktu `end_effector` w metrach i siłę chwytaka. IK utrzymuje orientację w dół, startując od poprzednich zadanych kątów. Nie wybiera obiektów ani celów i nie uruchamia skryptu chwytu. Ograniczenia współrzędnych końcówki nie stanowią pełnej kontroli kolizji ramienia.

Test przelicza zapisane akcje przegubów przez kinematykę prostą (FK) i odtwarza je przez nowy kontroler. Nie jest to model wytrenowany na nowych wyjściach.

```powershell
uv run python scripts/check_cartesian_replay.py
uv run python scripts/check_cartesian_replay.py --all
```

Wyniki i ślady trafiają do `outputs/diagnostics/cartesian-replay-*`. Istniejące wagi mają 7 wyjść i pozostają w zwykłym `rollout.py`; nie można nazwać ich modelem kartezjańskim ani podłączyć bezpośrednio do adaptera z 4 wyjściami. Konfiguracja eksperymentu: `configs/cartesian-action-check.json`. Na etapie testu żaden dataset nie jest tworzony ani publikowany.

Pełna kontrola 150 istniejących demonstracji w adapterze XYZ zakończyła się 150/150 sukcesów odtwarzania (podniesienie, odłożenie, HOME). To wynik kontrolera na akcjach eksperta, a nie skuteczność wyuczonej sieci.

## Skonwertowany zbiór akcji XYZ

```powershell
uv run python scripts/convert_cartesian_dataset.py
```

Konwersja tworzy osobny lokalny `outputs/datasets/lite6-cartesian-mix-512-150`, zmienia wyłącznie akcje i ich statystyki. Stan nadal ma 7 wartości, RGB i podział epizodów pozostają takie same. Filmy są lokalnie dowiązaniami twardymi do niezmiennych plików źródłowych (lub kopiami, gdy system nie obsługuje dowiązań); nie edytuj ich w miejscu. Usunięcie jednej nazwy dowiązania nie usuwa drugiej, ale zapis w istniejącym pliku zmieniłby wspólne bajty. Konwersja nie wysyła danych do żadnej usługi.

Nowa konfiguracja sceny i akcji: `configs/task-cartesian.json`. Plan diagnostycznego treningu na epizodzie 0:

```powershell
uv run python scripts/train_single_episode.py --config configs/cartesian-single-episode-check.json --print-command
```

20 000 kroków, batch8 i chunk25 są takie same jak w poprzednim teście jednego epizodu. Nowy katalog modelu: `act-lite6-cartesian-single-episode-check`. Nie używaj wag z 7 wyjściami do modelu XYZ z 4 wyjściami. Sam odczyt zbioru ani udane odtworzenie akcji eksperta nie dowodzą powodzenia przyszłej sieci.

Po przyszłym treningu modelu z 4 wyjściami `rollout.py` rozpoznaje kształt akcji i wykonuje XYZ przez adapter IK. Model z 7 wyjściami zachowuje dotychczasowe wykonanie przegubowe. Typ sterowania jest drukowany i zapisywany w raporcie.

```powershell
uv run python scripts/rollout.py --model models/act-lite6-cartesian-single-episode-check --task-config configs/task-cartesian.json --seed 0
```

Ta komenda wymaga dopiero wytrenowanych nowych wag; na etapie konwersji nie istnieją.

## Historia eksperymentów i zabezpieczony pokaz

`experiments/registry.json` dokumentuje hipotezy, parametry, rzeczywiste gałęzie i dostępne raporty każdej próby. Nowsze zmiany sprzężenia zwrotnego i dekodowania chwytaka były badane na osobnych gałęziach i nie zakończyły pełnego zadania. Nie traktować ich jako działającego rozwiązania.

Zweryfikowany model wąskiego obszaru pozostaje dostępny:

```powershell
uv run python scripts/rollout.py --model models/act-lite6-single-cube --task-config configs/task-narrow-verified.json --seed 2000 --seconds 60
```

Ta demonstracja dotyczy małego losowego obszaru startowego, nie szerokiego. Jest odrębna od nieudanych wariantów szerokiego obszaru. Dane, wagi i surowe raporty nie należą do Gita.
